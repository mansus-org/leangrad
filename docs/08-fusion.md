# 8. Kernel fusion: touch memory once

**Read:** `LeanGrad/Gpu/Fusion.lean` (twin `leangrad/gpu/fusion.py`), the
kernel `gpu/kernels/rowfused.comp`, and `lowerGroup` in
`LeanGrad/Gpu/Plan.lean`.
**Run:** `lake exe perceptron` prints the fused group and its row program.
`--fuse=off` gives the unfused plan for comparison.

## Why

Lesson 7's measurement: one training step reads the 512 MiB matrix X twice,
forward in `X·w` and backward in `Xᵀg`, and that's the whole cost. Everything
between the two is per-row arithmetic on vectors of length B, under 1% of the
bytes. The only way to go faster is to read X **once**.

Row r of the forward needs only row r of X. Row r's contribution to the
backward, g_r·X[r], needs only row r of X and the scalar g_r. And g_r depends
only on row r's z_r = X[r]·w through **row-local** operations
(`σ(z_r + b) − y_r`, …). So one kernel can load row r, compute z_r, run the
row-local nodes on scalars to get g_r, and add g_r·X[r] into Xᵀg while the row
is still in registers.

## Finding regions on the tape (`Fusion.group?`)

`group?` works in three steps, each a function: `grow` finds candidate nodes,
`Region.selfContained` rejects regions whose rows are needed elsewhere, and
`compileRegion` writes the row program. Starting from a `matvec A x` (the
anchor), `grow` walks forward over the tape:

- A node joins the group (becomes a **member**) if it reads the matvec's
  result, is element-wise on shape [rows], and reads nothing else that depends
  on the matvec. The last condition is what makes one pass enough: a member
  can't wait for a sum over all rows.
- `sum` of a member becomes a **sum the pass produces** (partials per
  subgroup).
- `matTvec A g` with g a member becomes **the accumulator**. This is the
  backward node, found on the same tape, because `grad` appended it there
  (lesson 2).
- Everything else a member reads is a **load**: a [rows] vector (y) or a
  scalar broadcast with `expand` (b, and the loss seed's scale). Broadcasts
  read only by members are inlined, so they never get a buffer.
- **Reject** the group if any member is needed outside it. The kernel stores
  no rows; asking for `z` as an output turns fusion off for that region
  (`test_fusion_keeps_rows_that_are_outputs`).

For the perceptron, 11 nodes (forward and backward) collapse into one pass
that produces `sum(d²)`, `db` and `dw`. The group compiles into a **row
program**, the tape in miniature, run once per row:

```
r0 = %0[row] · %2          the dot product, done by the kernel
r1 = load0[0]              b
r2 = r0 + r1               z
r3 = sigmoid r2            s
r4 = load1[row]            y
r5 = r3 - r4               d
r6 = r5 * r5
sum0 += r6                 → loss (after a scale)
r7 = load2[0]              the loss seed, 1/B
r8 = r7 * r5               the two halves of mul's VJP (d read twice)
r9 = r7 * r5
r10 = r8 + r9
r11 = r10 * r3 * (1 - r3)  sigmoid's VJP
sum1 += r11                → db
g = r11                    → dw += g · X[row]
```

Dispatches drop from 18 to 7 and barriers from 8 to 4. And X is read once.

## Making it fast: three measured steps

The first version interpreted the program from a GPU buffer. It was correct
and **disappointing: 3.80 ms, 141 GB/s**, against 5.59 ms unfused in the same run. That's
faster, but not the 2× the analysis promised.

**Step 1: read the machine code.** `RADV_DEBUG=shaders` dumps every kernel's
ISA. `rowfused` was 3,607 instructions, 654 of them `s_cmp_lt_i32`. Every
`reg[x]` with `x` read from memory became a binary search over 32 registers,
and scalar registers spilled. A GPU has no cheap indirect register access.
"Interpreter overhead" here means a branch tree on every operand.

**Step 2: specialization constants.** The program moved into the pipeline's
**specialization constants**: values the driver treats as compile-time
constants when it builds the pipeline. `[[unroll]]` plus constant opcodes and
indices lets the driver's compiler (NIR/ACO) fold every `switch` and turn
`reg[]` into plain registers. That's 777 instructions with no spills, 3.48 ms
and 154 GB/s. It is partial evaluation: an interpreter specialized to its
program is a compiler (Futamura's first projection). Each new program
compiles one new pipeline; the runtime caches pipelines by (kernel,
constants).

**Step 3: launch size.** Each subgroup loops over its share of the rows
(grid-stride) and writes one slot of partial results, which `segsum` adds up.
So the number of subgroups (`fusedSubgroups`) is a knob. A sweep at
131072 × 1024 (`uv run bench/fusion_slots.py`):

| subgroups | 128 | 256 | 384 | 448 | **512** | 576 | 640 | 768 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| ms/step | 5.32 | 3.31 | 2.74 | 2.69 | **2.69** | 2.75 | 2.81 | 2.80 | 3.27 | 3.08 |

Too few subgroups and memory sits idle. Too many and the time climbs again.
Each subgroup holds about 60 vector registers, so only so many fit on the GPU
at once. The extras wait for a second round (the **tail effect**), and every
extra slot is more work for `segsum`. 512 sits at the bottom of the valley:
**2.6 to 2.7 ms, about 200 GB/s of X**, about 2.1× the unfused plan. Lesson 7
has the full table.

**A cautionary tale from this step.** My first sweep had a cliff right past
512 (576 subgroups: 2.91 ms). I then gave `segsum` 8 threads per column
instead of 1, re-ran the sweep, and saw no change, so I concluded the second
pass didn't matter. In fact the build had never recompiled the C runtime:
Lake didn't know the runtime embeds the kernels (`fileTraces` in
`lakefile.lean` fixes that). With the new `segsum` really running, the cliff
flattened (576: 2.91 → 2.75 ms). Two lessons. Make sure the code you measure
is the code you changed. And a result that seems to show "no effect"
deserves as much suspicion as a surprising one.

## Compared with PyTorch

`torch.compile` (Inductor) fuses element-wise chains into their neighbours,
but its 5.17 ms is exactly two passes over X at 208 GB/s: the forward and
backward matrix-vector products stay separate kernels. Fusing across the forward/backward boundary needs the
backward on the same graph as the forward plus a pass that pairs `X·w` with
`Xᵀg`. Our tape has both by construction. The same idea at LLM scale is
**FlashAttention** (attention scores never reach memory) and Liger's **fused
linear cross-entropy** (the [tokens × vocab] logits never reach memory; lesson
13 does a version of it in PyTorch).

## Limits, and the exercises they suggest

1. **Columns ≤ 16 × subgroup size** (1,024 on the Radeon, 128 on llvmpipe),
   because the row lives in registers. Lift it: stage the row through
   `shared` memory, or loop over column tiles and re-read the row from cache
   for the accumulation. Measure both.
2. **No stores.** Add an `OP_STORE` so a member can also be an output. The
   fused kernel then writes that one [rows] vector, which is cheap compared
   with re-reading X.
3. **One matvec per group.** A 2-class softmax regression has two matvecs on
   the same X. Fuse both into one pass, with two dot products per row and
   two accumulators.
4. **Formal correctness.** Fusion must not change results beyond float
   rounding. State it in Lean, over ℝ with Mathlib: evaluating a group's row
   program on each row and summing gives the tape's sums and `matTvec`.
   That's the proof objective in the readme, on a real compiler pass.
