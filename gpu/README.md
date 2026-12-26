# gpu/: everything that runs on (or talks to) the GPU

Shared by both languages: the Lean engine links this C code directly, and the
Python package loads the same runtime as a shared library.

| file | what it is | chapter |
|---|---|---|
| `kernels/` | every GPU kernel, in GLSL, one file per kernel or family (see below) | 12, 15, 16, 20, 22 |
| `tape_vk.h`, `tape_vk.c` | a ~550-line Vulkan runtime: devices, buffers, pipelines, recording, barriers, runs | 11 |
| `lean_vk.c` | glue that lets Lean call tape_vk (Lean's C API is explained at its top) | 11 |
| `lean_kompute.cpp` | the same glue for the Kompute library, the comparison backend | 11 |
| `make_wgsl.py`, `wgsl/` | the kernels in WGSL for WebGPU (the book's pages), made from the same GLSL: run it after changing a kernel | 11 |

How kernels become something the GPU runs: `lakefile.lean` compiles each
`kernels/*.comp` with `glslc` into SPIR-V (portable GPU bytecode), writes the
results into `.lake/build/gpu/kernels.inc` as C arrays, and compiles that into
the runtime. At run time the GPU driver compiles SPIR-V to machine code when a
kernel is first used.

## kernels/

Start with `common.glsl` (what every kernel shares: how buffers and push
constants arrive). Then:

| kernel file | kernels | pattern |
|---|---|---|
| `elementwise.comp` | fill, add, sub, mul, scale, sigmoid, sigmoid_back, expand, silu, silu_back | one thread per entry |
| `sum.comp` | sum | reduction in one workgroup |
| `matvec.comp` | matvec | one subgroup per row |
| `mattvec_partial.comp`, `segsum.comp` | mattvec_partial, segsum | two-pass column sums |
| `outer.comp` | outer | one thread per entry |
| `rowfused.comp` | rowfused | forward and backward in one pass (fusion) |
| `gemm_naive.comp`, `gemm.comp` | matmul_naive, matmul, matmul_nt, matmul_tn | matrix products, naive and tiled |
| `rows.glsl` | (shared) | one workgroup per row, row reductions |
| `softmax.comp` | causal_softmax, softmax_back | row-wise |
| `rmsnorm.comp` | rmsnorm, rmsnorm_back | row-wise |
| `cross_entropy.comp` | cross_entropy, cross_entropy_back | row-wise |
| `rope.comp` | rope | one thread per column pair |
| `embed.comp` | embed, embed_back | gather and scatter |
| `decode_block.comp` | decode_block | a whole transformer block for one token |
| `probe.comp` | probe | reports the subgroup size |

The list of names the host can launch is `kernels` in `lakefile.lean`.
