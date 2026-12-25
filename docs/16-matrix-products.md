# 16. Matrix products: the compute-bound kernel

**Read:** `gpu/kernels/gemm_naive.comp`, then `gpu/kernels/gemm.comp`; then the
three ops and their VJPs.
**Run:** `cd python && uv run --group bench bench/gemm.py`

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean) (`matmul`, `matmulNT`, `matmulTN`); [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean) (their cases in `vjp`)
- **Python:** [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (`matmul`, `matmul_nt`, `matmul_tn`); [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py) (their cases in `vjp`)

## Matrix times matrix

Everything in chapters 4 to 15 was memory-bound: a matrix-vector product reads
each matrix entry once and does one multiply-add with it. A matrix-matrix
product C = A·B of n × n matrices does n³ multiply-adds on 3n² numbers (at
n = 1,024, about a billion multiply-adds on three million numbers), so each
number is used about n times. Its speed is set by the arithmetic and by how
well the kernel reuses data, and for once bandwidth is not the problem.
Transformers spend most of their time in matrix products, since every linear
layer is a GEMM (chapter 8).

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

To see where the first row comes from, use chapter 3's rule: Ā must have A's
shape, `[m, k]`, and be made of G, `[m, n]`, and B, `[k, n]`. Only G·Bᵀ fits.

The backward pass therefore never needs a transpose op, because the three ops
pass gradients only among themselves. Nothing is transposed in memory either:
one kernel file computes all three, and its functions `left` and `right` read A
or B with swapped indices.

The table can be checked by nudging, as in chapter 2. For each product the
program below writes Ā and B̄ with the table's formulas (in numpy, `@` and `.T`),
measures the slopes of L = sum(G · C) one entry at a time, and compares. Save it
as `python/mine/threeops.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
m, k, n = 3, 4, 5
G = rng.normal(size=(m, n))                  # the gradient that arrives at C

#            C                       shapes of A and B       A-bar                  B-bar
ops = {"A @ B":   (lambda A, B: A @ B,   ((m, k), (k, n)), lambda A, B: G @ B.T,   lambda A, B: A.T @ G),
       "A @ B.T": (lambda A, B: A @ B.T, ((m, k), (n, k)), lambda A, B: G @ B,     lambda A, B: G.T @ A),
       "A.T @ B": (lambda A, B: A.T @ B, ((k, m), (k, n)), lambda A, B: B @ G.T,   lambda A, B: A @ G)}

def nudged(f, x, h=1e-6):
    """The slope of L = sum(G * C) with respect to each entry of x, measured by nudging it."""
    out = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        out[i] = ((G * f(up)).sum() - (G * f(down)).sum()) / (2 * h)
    return out

if __name__ == "__main__":
    for name, (f, (a, b), back_a, back_b) in ops.items():
        A, B = rng.normal(size=a), rng.normal(size=b)
        worst = max(np.abs(back_a(A, B) - nudged(lambda x: f(x, B), A)).max(),
                    np.abs(back_b(A, B) - nudged(lambda x: f(A, x), B)).max())
        print(f"C = {name:8} A-bar {list(back_a(A, B).shape)}, B-bar {list(back_b(A, B).shape)}, worst difference from nudging: {'below 1e-6' if worst < 1e-6 else worst}")
```

```
$ uv run mine/threeops.py
C = A @ B    A-bar [3, 4], B-bar [4, 5], worst difference from nudging: below 1e-6
C = A @ B.T  A-bar [3, 4], B-bar [5, 4], worst difference from nudging: below 1e-6
C = A.T @ B  A-bar [4, 3], B-bar [4, 5], worst difference from nudging: below 1e-6
```

Each formula has the shape of the matrix it belongs to, and matches the nudged
slopes. Each one is again one of the three products, which is why the backward
pass needs no transpose op.

## From naive to tiled

The naive kernel runs one thread per entry of C. With A of shape `[m, k]` and
B of shape `[k, n]`, thread (i, j) reads row i of A and column j of B from
memory, k numbers each, for k multiply-adds. Every number is fetched again for
every product it takes part in.

The tiled kernel, `gemm.comp`, starts with **shared-memory tiling**. A
workgroup computes a 64 × 64 tile of C. For each slice of 16 along the inner
dimension, its 256 threads load a 64 × 16 block of A and a 16 × 64 block of B
into shared memory, wait at a barrier, and compute from there. Every number
loaded from memory then takes part in 64 products, each time read from shared
memory.

**Register blocking** does the same one level down, between shared memory and
registers. Each thread computes 4 × 4 entries: per step it reads 4 numbers of A
and 4 of B from shared memory and does 16 multiply-adds in registers, so every
number it reads from shared memory is used 4 times.

The loads are also coalesced. The thread layout for each load depends on which
index is contiguous in memory (row-major A vs Aᵀ), so neighbouring threads
always read neighbouring addresses.

<!-- figure: tiling | The tiled kernel. The shaded rows of A and columns of B produce the solid tile of C. At each step the workgroup copies one 64 × 16 slice of A and one 16 × 64 slice of B (shaded more densely) into shared memory, and every thread updates its 4 × 4 block of the tile. -->

## The factor of 64

For n × n matrices the naive kernel does n³ multiply-adds and fetches two
numbers for each: 2n³ reads. A tile of the tiled kernel needs 64 rows of A and
64 columns of B, 128·n numbers, and there are (n/64)² tiles, so
(n/64)² · 128·n = 2n³/64 reads. For n = 1,024, at 4 bytes per float32 number,
that is 8.6 GB against 0.13 GB:

| n = 1024 | bytes read | time at 200 GB/s | arithmetic at 14.8 TFLOP/s | measured |
|---|---|---|---|---|
| naive | 8.6 GB | 43 ms | 0.15 ms | 2.9 ms |
| tiled | 0.13 GB | 0.67 ms | 0.15 ms | 0.47 ms |

(The measured times come from the table in *Results*, as 2n³ operations over
the GFLOP/s.) Both kernels run *faster* than the bytes allow: the naive one
takes 2.9 ms, where moving its 8.6 GB at 200 GB/s would take 43 ms. The caches
do part of the tiling for us: neighbouring threads want the same rows and
columns, so many reads never reach memory. The count still explains the
ranking, and why the naive kernel gets worse as n grows: once the matrices no
longer fit in the caches, its 2n³ reads really do reach memory.

The index arithmetic of the tiled kernel fits in a short program. Each pass of
the middle loop is one workgroup: it computes a 64 × 64 tile of C from slices of
16, and counts what it loads into shared memory. The last lines count
workgroups against the 40 compute units; that is a model, with every workgroup
taking as long as any other. Save it as `python/mine/tiles.py`:

```python
import numpy as np

T, S, units = 64, 16, 40                     # tile of C per workgroup, slice of the inner dimension, compute units

def tiled(A, B):
    """A @ B by workgroups: each computes a T x T tile of C, from slices of S loaded together. Returns C and the reads."""
    (m, k), n = A.shape, B.shape[1]
    C, reads = np.zeros((m, n)), 0
    for i in range(0, m, T):
        for j in range(0, n, T):             # one workgroup
            for s in range(0, k, S):
                a, b = A[i:i + T, s:s + S], B[s:s + S, j:j + T]   # copied into shared memory
                reads += a.size + b.size
                C[i:i + T, j:j + T] += a @ b
    return C, reads

def busy(m, n):
    """Share of the compute units that have a workgroup, counting the rounds the last workgroups need."""
    groups = -(-m // T) * -(-n // T)
    return groups, groups / (units * -(-groups // units))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 1024
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    C, reads = tiled(A, B)
    print(f"n = {n}: naive {2 * n**3:,} reads ({8 * n**3 / 1e9:.1f} GB), tiled {reads:,} ({4 * reads / 1e9:.2f} GB), {2 * n**3 // reads} times fewer")
    print(f"the tiled product equals A @ B: {np.allclose(C, A @ B)}")
    print("  m     n   workgroups   compute units busy")
    for m, n in ((128, 64), (256, 256), (512, 512), (1024, 1024), (2048, 2048)):
        groups, share = busy(m, n)
        print(f"{m:5d} {n:5d} {groups:10d} {share:20.0%}")
```

```
$ uv run mine/tiles.py
n = 1024: naive 2,147,483,648 reads (8.6 GB), tiled 33,554,432 (0.13 GB), 64 times fewer
the tiled product equals A @ B: True
  m     n   workgroups   compute units busy
  128    64          2                   5%
  256   256         16                  40%
  512   512         64                  80%
 1024  1024        256                  91%
 2048  2048       1024                  98%
```

The tiled kernel loads 64 times fewer numbers than the naive one, as 2n³/64
predicted, and its product is the same. The table shows why small matrices
suffer: 256 × 256 makes 16 workgroups for 40 compute units, and the tiny
transformer's 128 × 64 product makes 2. From 1,024 on the units are nearly all
busy.

## Build it: count the reads

The claim that the caches do part of the tiling took one sentence to make.
Checking it takes a short program, because you have to write the cache
yourself. This one is as simple as a cache can be: it holds a fixed count of
numbers, and when it is full, it drops the one that hasn't been used for
longest. Save this as `python/mine/misses.py`:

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

Every row does the same 262,144 multiply-adds. The reads fall as 2n³ divided by
the tile size (per multiply-add, 2/4 = 0.5 and 2/8 = 0.25, plus a little) and
then jump back up: tile 16 reads 294,912 numbers, more than tile 1. The turn
comes where the tiles stop fitting. Three tiles of 8 are 192 numbers and fit
into 256; three tiles of 16 are 768 and don't. A tile that is too large is as
bad as none, because each number is thrown out of the cache just before its
next use.

(Tile 1 needs one read per multiply-add, not two: while the cache sweeps through
one row of A, that row stays in it. The same luck lets the naive kernel beat its
byte count in the table above.)

The best tile is therefore the largest one that fits. With room for M numbers,
three t × t tiles fit when 3t² ≤ M, that is, for t up to √(M/3). The reads then
come to 2n³ / √(M/3) = 2√3 · n³ / √M:

    2n³ / t  ≈  3.5 · n³ / √M

No cleverer order of the loops does much better. Hong and Kung proved in 1981
that *no* order of the n³ multiply-adds needs fewer reads than some constant
times n³/√M, so up to that constant, tiling is the best there is. The square
root is bad news for anyone buying fast memory: four times as much of it only
halves the traffic.

Real machines have several levels of fast memory, each with its own M, so
kernels for them tile several times over: caches, shared memory, registers. In
our kernel, the 64 is the shared-memory level and the 4 is the register level.

## Results

The table gives the speed of C = A·B for n × n matrices on the Radeon 8060S, in
GFLOP/s (higher is better). Our kernels are float32; PyTorch runs in both
float32 and bfloat16:

| n | naive | tiled | PyTorch float32 | PyTorch bfloat16 |
|---|---:|---:|---:|---:|
| 256 | 375 | 544 | 630 | 725 |
| 512 | 879 | **2,567** | 1,156 | 2,076 |
| 1024 | 729 | **4,536** | 1,430 | 14,747 |
| 2048 | 445 | **3,920** | 3,044 | 22,609 |
| 4096 | skipped (too slow) | **3,784** | 3,132 | 23,657 |

These are medians of three runs. PyTorch's numbers move a lot from run to run
(float32 at n = 1,024 ranged from 572 to 1,932), while ours move by up to 16%.
The tiled kernel matches numpy within 4e-4 at every size.

<!-- figure: gemm-speed | Measured speed of four ways to multiply n × n matrices (median of three runs, log scale). Our tiled float32 kernel beats PyTorch's float32 from n = 512 on; PyTorch in bfloat16 runs on the matrix cores and is 3 to 6 times faster than our kernel from n = 1,024 on. -->

From n = 1,024 on, tiling makes the kernel 6 to 9 times faster than the naive
one, on the same arithmetic: only the data movement changed. In float32, the
tiled kernel beats PyTorch from n = 512 on, which is less of a boast than it
sounds, because PyTorch's float32 path is not its fast path on this GPU. At
n = 256 PyTorch still wins: 64 × 64 tiles give only 16 workgroups for 40
compute units.

PyTorch in bfloat16 is another matter. From n = 1,024 on it is 3 to 6 times
faster than our float32 kernel, and it runs on the **matrix cores**: WMMA
instructions, each of which multiplies small blocks of 16-bit numbers at once.
Modern GEMM speed comes from these instructions much more than from any better
float32 loop. On top of what `gemm.comp` does, production GEMMs add:

- matrix-core instructions (WMMA on RDNA 3.5, `VK_KHR_cooperative_matrix`
  in Vulkan);
- double buffering (load the next tile while computing this one);
- vectorized loads;
- per-shape tuning of tile sizes.

Below n = 256 the shortage of workgroups gets worse. Small matrices (the tiny
transformer's 128 × 64 × 16, chapter 20) can't fill the GPU with 64 × 64 tiles:
they make one or two workgroups for 40 compute units. That's why real engines
pick kernels per shape: which GEMM is fastest depends on the size you ask about.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-16).

- **P1.** A 4 × 4 matrix product, computed one entry at a time, reads a full row
  and a full column for each entry. How many reads is that? How many are left
  with 2 × 2 tiles that stay in fast memory while they are used?
- **P2.** Do the same for 1,024 × 1,024 with tiles of 64, in bytes of float32.
- **P3.** A cache holds 32 KB. What is the largest tile, if three tiles of float32
  must fit? How many numbers does a 1,024 × 1,024 product then read? What does
  a cache four times as large buy?
- **I1.** Multiply two random 8 × 8 matrices tile by tile, with tiles of 4 and `@`
  for each pair of tiles. Count the pairs, and compare the result with `A @ B`.

## Exercises

1. Change `TILE` to 32 and to 128 (and the per-thread block to match), and
   measure. What limits each?
2. Double-buffer the shared memory: two copies of `As`/`Bs`, loading slice
   k + 1 while computing slice k. Does it help on this GPU?
3. Load with `vec4` (four floats per instruction) and measure.
4. Read about `VK_KHR_cooperative_matrix` (GLSL `coopmat`). Port the inner
   loop to it in fp16. This port is the step from a teaching GEMM to a fast one.

## Further reading

- Volkov and Demmel, "Benchmarking GPUs to tune dense linear algebra", SC 2008. Register blocking, and an analysis of GPU GEMM built on benchmarks of the hardware. <https://doi.org/10.1109/SC.2008.5214359>
- Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog". A GEMM taken from naive to fast in measured steps. <https://siboehm.com/articles/22/CUDA-MMM>
- AMD GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA": the matrix-core instructions. <https://gpuopen.com/learn/wmma_on_rdna3/>
- Khronos, VK_KHR_cooperative_matrix: matrix cores from Vulkan. <https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html>
- Hong and Kung, "I/O complexity: the red-blue pebble game", STOC 1981. The lower bound on reads. <https://doi.org/10.1145/800076.802486>
