# 5. Writing kernels: parallel patterns on a GPU

**Read:** `gpu/kernels/`: `common.glsl` first (what every kernel shares), then
`elementwise.comp`, `sum.comp`, `matvec.comp`, `mattvec_partial.comp`,
`segsum.comp`, `outer.comp`. One kernel (or one family) per file, a few lines of
GLSL each, compiled to SPIR-V by `glslc` (`kernels` in lakefile.lean).
**Run:** `lake exe check` runs every kernel against the CPU.

## The execution model, in one paragraph

A dispatch launches a grid of **workgroups** (`local_size_x` threads each,
64 or 256 here). Threads of one workgroup can share fast on-chip memory
(`shared`) and synchronize with `barrier()`. Within a workgroup, the hardware
runs threads in lockstep groups called **subgroups** (AMD: waves of 32 or 64;
NVIDIA: warps of 32). Subgroup operations like `subgroupAdd` combine values
across lanes with no memory at all. Different workgroups can't synchronize
inside a dispatch, so cross-workgroup combination needs a second dispatch.

## The patterns, from easiest to hardest

**Element-wise (one thread per element).** `add`, `mul`, `sigmoid`, …:
`i = gl_GlobalInvocationID.x; if (i < n) o[i] = f(a[i], b[i])`. Neighbouring
threads touch neighbouring addresses, so a subgroup's loads merge into a few
wide memory transactions. That's **coalescing**, the first rule of GPU memory.

**Reduction inside a workgroup (`sum`).** Each thread sums a strided slice,
then the workgroup halves the active threads at each step through `shared`
memory, a tree of depth log₂(256) = 8. It uses one workgroup, so one compute
unit out of 40: fine for the tiny vectors it gets here, and a bottleneck on
big ones (exercise 2).

**One subgroup per row (`matvec`).** Each subgroup takes a row of A. Its
lanes read the row side by side (coalesced), each keeps a partial dot product,
and `subgroupAdd` combines them. The rows are **grid-strided**
(`r += total subgroups`), so the kernel is correct for any launch size and any
subgroup size (64 on the Radeon, 8 on llvmpipe).

**A column reduction in two passes (`mattvec_partial` + `segsum`).** Aᵀy
sums down the columns, over all 131,072 rows. One thread per column gives
1,024 threads, too few to keep memory busy. So pass 1 splits the rows into
chunks of 512 and writes a partial result per chunk. Pass 2 (`segsum`) adds
the chunks up, again with several threads per column. Float atomics could do
it in one pass, but in an order that changes from run to run, which breaks
determinism (lesson 3).

**Fused (`rowfused`).** Lesson 8.

## Kernel arguments

The runtime fixes one interface for every kernel: up to 8 storage buffers
(binding 0 is the output) and four 32-bit push constants `{m, n, k, u}`. A
float operand travels as the bits of `u` (`uintBitsToFloat`). This keeps the
runtime generic: adding a kernel means adding GLSL and a name in
`lakefile.lean`, with no C changes. The cost is a little ceremony in the
lowering (lesson 6).

## Exercises

1. **Speed of light.** Write `stream`, a kernel that only reads X and sums it
   (one subgroup per row, partials per subgroup, then `segsum`). Benchmark it
   at 512 MiB. That's the fastest any one-pass algorithm over X can run on
   this machine. How close is `rowfused` (lesson 8)?
2. Turn `sum` into a two-pass reduction like `matvec` + `segsum`, and measure
   it on a 10⁸-element vector.
3. `matvec` gives each subgroup one row of 1,024 floats: 16 loads per lane.
   Try two rows per subgroup per iteration. More loads in flight per wave
   helps latency hiding. Measure.
4. Read the disassembly: `RADV_DEBUG=shaders lake exe perceptron 2> dump.txt`
   prints every kernel's machine code. Find `matvec`'s loads
   (`buffer_load_b32`), the cross-lane reduction (`DPP` or `ds_swizzle`), and
   count the instructions.
