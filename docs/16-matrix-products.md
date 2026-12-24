# 16. Matrix products: the compute-bound kernel

**Read:** `gpu/kernels/gemm_naive.comp`, then `gpu/kernels/gemm.comp`; then the
three ops and their VJPs.
**Run:** `cd python && uv run --group bench bench/gemm.py`

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean) (`matmul`, `matmulNT`, `matmulTN`); [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean) (their cases in `vjp`)
- **Python:** [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (`matmul`, `matmul_nt`, `matmul_tn`); [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py) (their cases in `vjp`)

## Why matrix products are different

Everything in chapters 4 to 15 was memory-bound: a matrix-vector product reads
each matrix entry once and does one multiply-add with it. A matrix-matrix
product C = A·B (n × n) is a different animal. It does n³ multiply-adds on 3n²
numbers, so each number is used about n times, and its speed is set by
arithmetic and by how well the kernel reuses data; bandwidth, for once, is
not the problem. This is also where transformers spend most of their time,
since every linear layer is a GEMM.

## Three ops, closed under differentiation

`matmul A B` = A·B, `matmulNT A B` = A·Bᵀ and `matmulTN A B` = Aᵀ·B. In the
table below, G is the gradient that arrives at the result C (∂L/∂C), and Ā and
B̄ are the gradients each op's VJP passes back to A and B (the adjoint notation
of chapter 5). Each op's VJPs turn out to be the other two:

| forward | Ā | B̄ |
|---|---|---|
| C = A·B | G·Bᵀ (matmulNT G B) | Aᵀ·G (matmulTN A G) |
| C = A·Bᵀ | G·B (matmul G B) | Gᵀ·A (matmulTN G A) |
| C = Aᵀ·B | B·Gᵀ (matmulNT B G) | A·G (matmul A G) |

So the backward pass never needs a transpose op, which is tidier than it has
any right to be. One kernel file serves all three: `left` and `right` read A or
B with swapped indices.

(To see where the first row comes from, use chapter 3's rule: Ā must have A's
shape, `[m, k]`, and be made of G, `[m, n]`, and B, `[k, n]`. Only G·Bᵀ fits.)

## From naive to tiled

**Naive** (one thread per entry of C): with A of shape `[m, k]` and B of shape
`[k, n]`, thread (i, j) reads row i of A and column j of B from memory, k
numbers each, for k multiply-adds. Every number is fetched again for every
product it takes part in.

**Tiled** (`gemm.comp`):

1. **Shared-memory tiling.** A workgroup computes a 64 × 64 tile of C. For each
   slice of 16 along the inner dimension, its 256 threads load a 64 × 16 block
   of A and a 16 × 64 block of B into shared memory, wait at a barrier, and
   compute from there. Each loaded number serves 64 products.
2. **Register blocking.** Each thread computes 4 × 4 entries: per step it reads
   4 numbers of A and 4 of B from shared memory and does 16 multiply-adds in
   registers.
3. **Coalesced loads.** The thread layout for each load depends on which
   index is contiguous in memory (row-major A vs Aᵀ), so neighbouring threads
   always read neighbouring addresses.

<!-- figure: tiling | The tiled kernel. The shaded rows of A and columns of B produce the dark tile of C. At each step the workgroup copies one 64 × 16 slice of A and one 16 × 64 slice of B (dark) into shared memory, and every thread updates its 4 × 4 block of the tile. -->

So every number loaded from memory is used 64 times from shared memory, and
every number a thread reads from shared memory is used 4 times from its
registers.

## Where the 64 comes from

Count the reads. For n × n matrices the naive kernel does n³ multiply-adds and
fetches two numbers for each: 2n³ reads. A tile of the tiled kernel needs 64
rows of A and 64 columns of B, 128·n numbers, and there are (n/64)² tiles, so
(n/64)² · 128·n = 2n³/64 reads. For n = 1,024, at 4 bytes per float32 number,
that is 8.6 GB against 0.13 GB:

| n = 1024 | bytes read | time at 200 GB/s | arithmetic at 14.8 TFLOP/s | measured |
|---|---|---|---|---|
| naive | 8.6 GB | 43 ms | 0.15 ms | 2.9 ms |
| tiled | 0.13 GB | 0.67 ms | 0.15 ms | 0.47 ms |

(Measured times from the table below, as 2n³ operations over the GFLOP/s.) Both
kernels are *faster* than the bytes allow. Is a law being broken? No: the
caches do part of the tiling for us. Neighbouring threads want the same rows
and columns, so many reads never reach memory. The count still explains the
ranking, and why the naive kernel gets worse as n grows: larger matrices no
longer fit in the caches, and then its 2n³ reads become real.

## Build it: count the reads

"The caches do part of the tiling for us" is the kind of sentence that costs
nothing to say and a little work to check, so let's check it. Write the cache yourself. This one is
as simple as a cache can be: it holds a fixed count of numbers, and when it is
full, it drops the one that hasn't been used for longest. Save this as
`python/mine/misses.py`:

```python
from collections import OrderedDict

class Cache:
    """Fast memory for `size` numbers. When it is full, the one unused for longest goes."""
    def __init__(self, size):
        self.size, self.data, self.misses = size, OrderedDict(), 0
    def touch(self, *address):
        if address in self.data:
            self.data.move_to_end(address)
        else:
            self.misses += 1
            self.data[address] = True
            if len(self.data) > self.size:
                self.data.popitem(last=False)

def product(n, tile, size):
    """Count the slow reads of an n x n matrix product, tile by tile (tile 1 = entry by entry)."""
    cache = Cache(size)
    for I in range(0, n, tile):
        for J in range(0, n, tile):
            for K in range(0, n, tile):          # one tile of A times one tile of B
                for i in range(I, I + tile):
                    for j in range(J, J + tile):
                        for k in range(K, K + tile):
                            cache.touch("A", i, k)
                            cache.touch("B", k, j)
                            cache.touch("C", i, j)
    return cache.misses

n, size = 64, 256
print(f"{n} x {n}: {n**3:,} multiply-adds, a cache of {size} numbers")
for tile in (1, 2, 4, 8, 16, 32):
    m = product(n, tile, size)
    print(f"tile {tile:2}: three tiles hold {3 * tile**2:4} numbers, {m:7,} reads, {m / n**3:.2f} per multiply-add")
```

```
$ uv run mine/misses.py
64 x 64: 262,144 multiply-adds, a cache of 256 numbers
tile  1: three tiles hold    3 numbers, 270,336 reads, 1.03 per multiply-add
tile  2: three tiles hold   12 numbers, 266,240 reads, 1.02 per multiply-add
tile  4: three tiles hold   48 numbers, 135,168 reads, 0.52 per multiply-add
tile  8: three tiles hold  192 numbers,  88,448 reads, 0.34 per multiply-add
tile 16: three tiles hold  768 numbers, 294,912 reads, 1.12 per multiply-add
tile 32: three tiles hold 3072 numbers, 278,528 reads, 1.06 per multiply-add
```

The arithmetic is the same in every row. The reads fall as 2n³ divided by the
tile size, 2/4 = 0.5 and 2/8 = 0.25 plus a little, and then jump back up. The
turn comes where the tiles stop fitting: three tiles of 8 are 192 numbers and
fit into 256; three tiles of 16 are 768 and don't. A tile that is too large is
as bad as none, because each number is thrown out just before its next use,
like a library book returned the day before you need it again.

(Tile 1 needs one read per multiply-add, not two. While the cache sweeps through
one row of A, that row stays in it. This is the naive kernel's luck in the table
above.)

So the best tile is the largest one that fits. With room for M numbers, three
t × t tiles fit when 3t² ≤ M, that is, for t up to √(M/3). The reads then come
to 2n³ / √(M/3) = 2√3 · n³ / √M:

    2n³ / t  ≈  3.5 · n³ / √M

Could a cleverer order do better than that? Not by much. Hong and Kung proved in
1981 that *no* order of the n³ multiply-adds needs fewer reads than some
constant times n³/√M, so tiling is no lucky trick: up to the constant, it is
the best there is. The √ is worth remembering too, if only as a warning to
anyone shopping for cache: four times the fast memory only halves the traffic.

Real machines have several levels, each with its own M, so real kernels tile
several times: caches, shared memory, registers. The 64 and the 4 of our kernel
are two of those levels.

## Results

C = A·B, n × n, Radeon 8060S (GFLOP/s, higher is better). Ours are float32;
PyTorch runs both float32 and bfloat16:

| n | naive | tiled | PyTorch float32 | PyTorch bfloat16 |
|---|---:|---:|---:|---:|
| 256 | 375 | 544 | 630 | 725 |
| 512 | 879 | **2,567** | 1,156 | 2,076 |
| 1024 | 729 | **4,536** | 1,430 | 14,747 |
| 2048 | 445 | **3,920** | 3,044 | 22,609 |
| 4096 | skipped (too slow) | **3,784** | 3,132 | 23,657 |

These are medians of three runs. PyTorch's numbers move a lot from run to run
(float32 at n = 1,024: 572 to 1,932), ours by up to 16%. The tiled kernel
matches numpy within 4e-4 at every size.

<!-- figure: gemm-speed | Measured speed of four ways to multiply n × n matrices (median of three runs, log scale). Our tiled float32 kernel beats PyTorch's float32 from n = 512 on; PyTorch in bfloat16, on the matrix cores, is in another league. -->

Tiling is worth 6 to 9 times over the naive kernel from n = 1,024 on, with the
same arithmetic; only the data movement changed. In float32, the tiled kernel
beats PyTorch from n = 512 on, which is less of a boast than it sounds:
PyTorch's float32 path is not its fast path on this GPU. At n = 256
PyTorch still wins, because 64 × 64 tiles give only 16 workgroups for 40
compute units.

From n = 1,024 on, PyTorch in bfloat16 is 3 to 6 times faster than our float32
kernel, and there it is playing a different game. It runs on the matrix cores: WMMA
instructions, each of which multiplies small blocks of 16-bit numbers at once.
That is where modern GEMM speed comes from, much more than from any better
float32 loop. Production GEMMs add:

- matrix-core instructions (WMMA on RDNA 3.5, `VK_KHR_cooperative_matrix`
  in Vulkan);
- double buffering (load the next tile while computing this one);
- vectorized loads;
- per-shape tuning of tile sizes.

And small matrices (the tiny transformer's 128 × 64 × 16) can't fill the GPU
with 64 × 64 tiles: they make one or two workgroups for 40 compute units.
That's why real engines pick kernels per shape, and why "the fastest GEMM" is
always a question with a size attached.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-16).

- **P1.** A 4 × 4 matrix product, computed one entry at a time, reads a full row
  and a full column for each. How many reads is that? How many are left with 2 × 2
  tiles that are kept in fast memory while they are used?
- **P2.** Do the same for 1,024 × 1,024 with tiles of 64, in bytes of float32.
- **P3.** A cache holds 32 KB. What is the largest tile, if three tiles of float32
  must fit? How many numbers does a 1,024 × 1,024 product then read? What does
  a cache four times as large buy?
- **I1.** Multiply two random 8 × 8 matrices tile by tile, with tiles of 4 and `@`
  for each pair of tiles. Count the pairs, and compare the result with `A @ B`.

## Exercises

1. Change `TILE` to 32 and to 128 (and the per-thread block accordingly).
   Measure. What limits each?
2. Double-buffer the shared memory: two copies of `As`/`Bs`, loading slice
   k + 1 while computing slice k. Does it help on this GPU?
3. Load with `vec4` (four floats per instruction) and measure.
4. Read about `VK_KHR_cooperative_matrix` (GLSL `coopmat`). Port the inner
   loop to it in fp16. That is the step from "teaching GEMM" to "fast GEMM".

## Further reading

- Volkov and Demmel, "Benchmarking GPUs to tune dense linear algebra", SC 2008. Register blocking and the classic analysis of GPU GEMM. <https://doi.org/10.1109/SC.2008.5214359>
- Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog". A GEMM taken from naive to fast in measured steps. <https://siboehm.com/articles/22/CUDA-MMM>
- AMD GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA": the matrix-core instructions. <https://gpuopen.com/learn/wmma_on_rdna3/>
- Khronos, VK_KHR_cooperative_matrix: matrix cores from Vulkan. <https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html>
- Hong and Kung, "I/O complexity: the red-blue pebble game", STOC 1981. The lower bound on reads. <https://doi.org/10.1145/800076.802486>
