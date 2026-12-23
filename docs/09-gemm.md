# 9. GEMM: the compute-bound kernel

**Read:** `gpu/kernels/gemm_naive.comp`, then `gpu/kernels/gemm.comp`; the
`matmul` ops in `LeanGrad/Tape.lean` and their VJPs in `LeanGrad/Autodiff.lean`.
**Run:** `cd python && uv run --group bench bench/gemm.py`

## Why matrix products are different

Everything in lessons 1 to 8 was memory-bound: a matrix-vector product reads
each matrix entry once and does one multiply-add with it. A matrix-matrix
product C = A·B (n × n) does n³ multiply-adds on 3n² numbers, so each number
is used about n times. Its speed is set by arithmetic and by how well the
kernel reuses data, not by bandwidth. Transformers spend most of their time
here: every linear layer is a GEMM.

## Three ops, closed under differentiation

`matmul A B` = A·B, `matmulNT A B` = A·Bᵀ and `matmulTN A B` = Aᵀ·B. Each
one's VJPs are the other two:

| forward | Ā | B̄ |
|---|---|---|
| C = A·B | G·Bᵀ (matmulNT G B) | Aᵀ·G (matmulTN A G) |
| C = A·Bᵀ | G·B (matmul G B) | Gᵀ·A (matmulTN G A) |
| C = Aᵀ·B | B·Gᵀ (matmulNT B G) | A·G (matmul A G) |

So the backward pass never needs a transpose op. One kernel file serves all
three: `left` and `right` read A or B with swapped indices.

## From naive to tiled

**Naive** (one thread per entry of C): thread (i, j) reads row i of A and
column j of B from memory, k numbers each, for k multiply-adds. Every number is
fetched again for every product it takes part in.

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

Median of three runs. PyTorch's numbers move a lot from run to run (float32
at n = 1024: 572 to 1,932), ours by up to 16%. The tiled kernel matches numpy
within 4e-4 at every size.

What to take from it:

- Tiling is worth 6 to 9 times over the naive kernel from n = 1024 on, with
  the same arithmetic. Only the data movement changed.
- In float32, the tiled kernel beats PyTorch from n = 512 on: PyTorch's
  float32 path is not its fast path on this GPU. At n = 256 PyTorch still
  wins: 64 × 64 tiles give only 16 workgroups for 40 compute units.
- In bfloat16, PyTorch is 3 to 6 times faster than our float32 kernel. It
  runs on the matrix cores: WMMA instructions, each of which multiplies small
  blocks of 16-bit numbers at once. That, not a better float32 loop, is where
  modern GEMM speed comes from. Production GEMMs add:
  - matrix-core instructions (WMMA on RDNA 3.5, `VK_KHR_cooperative_matrix`
    in Vulkan);
  - double buffering (load the next tile while computing this one);
  - vectorized loads;
  - per-shape tuning of tile sizes.
- Small matrices (the tiny transformer's 128 × 64 × 16) can't fill the GPU
  with 64 × 64 tiles: one or two workgroups for 40 compute units. That's why
  real engines pick kernels per shape.

## Exercises

1. Change `TILE` to 32 and to 128 (and the per-thread block accordingly).
   Measure. What limits each?
2. Double-buffer the shared memory: two copies of `As`/`Bs`, loading slice
   k + 1 while computing slice k. Does it help on this GPU?
3. Load with `vec4` (four floats per instruction) and measure.
4. Read about `VK_KHR_cooperative_matrix` (GLSL `coopmat`). Port the inner
   loop to it in fp16. That is the step from "teaching GEMM" to "fast GEMM".
