# 15. Fusion: touch memory once

**Read:** the fusion pass, then the kernel `gpu/kernels/rowfused.comp`.
**Run:** `lake exe perceptron` prints the fused group and its row program.
`--fuse=off` gives the unfused plan for comparison. In Python:
`uv run examples/perceptron.py`, with `--no-fuse` for the unfused plan.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Gpu/Fusion.lean`](../LeanGrad/Gpu/Fusion.lean) (`grow`, `Region.selfContained`, `compileRegion`, `group?`); [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean) (`lowerGroup`)
- **Python:** [`python/src/leangrad/gpu/fusion.py`](../python/src/leangrad/gpu/fusion.py) (`grow`, `Region.self_contained`, `compile_region`, `group`); [`python/src/leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) (`lower_group`)

## Reading X once

One training step reads the 512 MiB matrix X twice, forward in `X·w` and
backward in `Xᵀg` (g is the gradient that comes back to `X·w`, one number per
row), and those two reads are the whole cost. Everything between them is
per-row arithmetic on vectors of length B, the number of rows, and it comes to
under 1% of the bytes. Chapter 8's arithmetic leaves exactly one way to go
faster: read X *once*.

One pass is enough, because each row can be finished on its own. The forward
needs only row r of X to compute z_r = X[r]·w. From z_r, a chain of
**row-local** operations (`σ(z_r + b) − y_r`, …), which read no other row,
produces g_r. And row r's contribution to the backward, g_r·X[r], needs only
row r of X and that one scalar g_r. So one kernel can load row r, compute z_r,
run the row-local nodes on scalars to get g_r, and add g_r·X[r] into Xᵀg while
the row is still in registers. Each row is loaded once and used by both
products.

<!-- figure: fusion | Why fusion halves the time of this step. Unfused, X is read by the forward matvec and again by the backward mattvec. Fused, each row is read once and everything between the two reads happens in registers. -->

The claim is easy to test on the CPU. The program below builds the perceptron's
tape for 1,000 rows, runs it with `cpu.run`, which reads X in `matvec` and again in
the backward `matTvec`, and then does the same step in one loop over the rows,
reading each row once. Save it as `python/mine/onepass.py`:

```python
import numpy as np
from leangrad import Tape, cpu, grad

B, n = 1000, 16
t = Tape()
X, y = t.input("X", (B, n)), t.input("y", (B,))
w, b = t.param("w", (n,)), t.param("b", ())
d = t.sub(t.sigmoid(t.add(t.matvec(X, w), t.expand(b, (B,)))), y)
loss = t.scale(1 / B, t.sum(t.mul(d, d)))
outputs = [loss, *grad(t, loss, [w, b])]

rng = np.random.default_rng(0)
env = {"X": rng.uniform(-1, 1, (B, n)), "y": rng.uniform(0, 1, B), "w": rng.uniform(-1, 1, n), "b": np.array(0.3)}
vals = cpu.run(t, env)                       # the tape, node by node: X is read by matvec, and again by matTvec

L, db, dw = 0.0, 0.0, np.zeros(n)
for row, target in zip(env["X"], env["y"]):  # one pass: each row is read once, and forgotten
    s = 1 / (1 + np.exp(-(row @ env["w"] + env["b"])))
    e = s - target
    g = 2 / B * e * s * (1 - s)              # everything between the two products needs only this row
    L, db, dw = L + e * e / B, db + g, dw + g * row

if __name__ == "__main__":
    print(f"rows of X read: {2 * B:,} by the tape, {B:,} by one pass")
    print(f"loss {vals[loss]:.6f}, one pass {L:.6f}")
    print(f"gradients agree: {np.allclose(dw, vals[outputs[1]], rtol=1e-9, atol=1e-12) and np.isclose(db, vals[outputs[2]], rtol=1e-9, atol=1e-12)}")
```

```
$ uv run mine/onepass.py
rows of X read: 2,000 by the tape, 1,000 by one pass
loss 0.146857, one pass 0.146857
gradients agree: True
```

The loop never holds more than one row of X and a few scalars, and it gets the
loss and both gradients that the tape gets from two passes.

## Fusion in general

Ours is one case of a transformation that every array compiler does. In
**vertical** fusion, a kernel and the one that reads its result become one, and
the result in between never goes to memory. `d = z − y` followed by `d · d` is
the simplest example: apart, the two kernels make 3 reads and 2 writes per
entry (with d read once); together, they make 2 reads and 1 write. In
**horizontal** fusion, two kernels that read the *same* input become one and
share the reading. Our group is both at once: a vertical chain from `X·w` to g,
and a horizontal join of the two passes over X.

Whether a fusion is allowed always comes down to the same test: *when the fused
loop reaches entry r, is everything entry r needs already known?* The table
applies it to the cases that matter here.

| first | then | in one pass? |
|---|---|---|
| element-wise | element-wise | yes: entry r needs only entry r |
| element-wise | sum | yes: add as you go |
| sum | anything that uses the total | no: the total is known only after the last row |
| `X·w` | row-local work, then `Xᵀg` | yes: g_r needs only row r |
| `Xᵀg` | anything that uses the result | no: every entry depends on all rows |

The third and fifth rows are the ones that stop a fused pass: a sum over all
rows can *end* a fused group, but it can never sit in its middle. Softmax inside
attention stops a pass in the same way, and getting past it takes a new
algorithm (chapter 35, item 3).

A sum in the middle looks like a hard stop, but an algorithm can get around it.
Attention needs a softmax over all scores, then a weighted sum of value rows.
The program below does that in one pass, keeping a running maximum and a running
total, and re-expressing what it has gathered whenever the maximum grows. Save
it as `python/mine/online.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
scores = rng.normal(0, 3, 1000)              # q . k_i for 1,000 keys
V = rng.normal(0, 1, (1000, 4))              # one value row for each key

p = np.exp(scores - scores.max())
wanted = (p / p.sum()) @ V                   # the usual way: all the scores first, then their total

m, total, out = -np.inf, 0.0, np.zeros(4)    # one pass, keeping only a running maximum and total
for s, v in zip(scores, V):
    m_new = max(m, s)
    scale = np.exp(m - m_new)                # what was gathered under the old maximum, re-expressed under the new
    total = total * scale + np.exp(s - m_new)
    out = out * scale + np.exp(s - m_new) * v
    m = m_new

if __name__ == "__main__":
    print("usual way: ", wanted.round(6))
    print("one pass:  ", (out / total).round(6))
    print(f"agree: {np.allclose(out / total, wanted, rtol=1e-9, atol=1e-12)}; numbers kept between rows: {len(scores):,} against {2 + len(out)}")
```

```
$ uv run mine/online.py
usual way:  [-0.271774 -0.105444 -0.430754  0.317657]
one pass:   [-0.271774 -0.105444 -0.430754  0.317657]
agree: True; numbers kept between rows: 1,000 against 6
```

The two results agree, and the pass keeps 6 numbers (the maximum, the total and
four accumulators) where the usual way keeps all 1,000 scores. The total is not
known until the last row, but it never has to be: the output is divided by it
once, at the end.

An allowed fusion still has to pay for itself, because it saves memory traffic
by spending registers. A larger kernel body keeps more values alive, so fewer
subgroups fit (chapter 10), and at some point the values *spill*: the compiler
runs out of registers and parks them in memory, which is exactly the traffic
you were trying to avoid. A compiler therefore needs a limit. Mine is crude:
one matrix, up to 1,024 columns, and only operations it knows.

## Finding regions on the tape (`Fusion.group?`)

`group?` calls `grow` to find candidate nodes, `Region.selfContained` to reject
regions whose rows are needed elsewhere, and `compileRegion` to write the row
program, in that order. Starting from a `matvec A x` (the anchor), `grow` walks
forward over the tape and builds the group out of these parts:

- A node joins the group (becomes a **member**) if it reads the matvec's
  result (directly or through other members), is element-wise on shape
  [rows], and reads nothing else that depends on the matvec. The last
  condition is what makes one pass enough: a member can't wait for a sum over
  all rows.
- `sum` of a member becomes a **sum the pass produces** (partials per
  subgroup).
- `matTvec A g` with g a member becomes **the accumulator**. This is the
  backward node, found on the same tape, because `grad` appended it there
  (chapter 5).
- Everything else a member reads is a **load**: a [rows] vector (y) or a
  scalar broadcast with `expand` (b, and the loss seed's scale). Broadcasts
  read only by members are inlined, so they never get a buffer.

`selfContained` then rejects the group if any member is needed outside it. The
kernel stores no rows, so asking for `z` as an output turns fusion off for that
region (`test_fusion_keeps_rows_that_are_outputs`).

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

Dispatches drop from 18 to 7 and barriers from 8 to 4, and (the point of the
whole exercise) X is read once.

## Making it fast

My first version was an interpreter: the kernel read the row program from a
GPU buffer and executed it instruction by instruction, for every row. It was
correct and disappointing, at 3.80 ms and 141 GB/s against 5.59 ms unfused in
the same run: faster, but well short of the 2× the analysis had promised.

**Step 1: read the machine code.** `RADV_DEBUG=shaders` dumps every kernel's
machine code (its ISA, the GPU's instruction set). `rowfused` came to 3,607
instructions, and 654 of them were `s_cmp_lt_i32`, an integer "less than"
comparison. A GPU can't cheaply pick a register by an index it only learns at
run time, so every `reg[x]` with `x` read from memory had become a binary
search over 32 registers, and scalar registers spilled. In this kernel,
"interpreter overhead" meant a branch tree on every operand.

**Step 2: specialization constants.** The program moved into the pipeline's
specialization constants (chapter 11), which the driver treats as compile-time
constants when it builds the pipeline. With `[[unroll]]` and constant opcodes
and indices, the driver's compiler (NIR/ACO) can fold every `switch` and turn
`reg[]` into plain registers. The kernel shrank to 777 instructions with no
spills, and the time fell to 3.48 ms and 154 GB/s. Each new program compiles
one new pipeline, and the runtime caches pipelines by (kernel, constants). The
trick is an old idea called partial evaluation: an interpreter specialized to
its program is a compiler (Futamura's first projection). That is a pleasingly
grand name for what a few constants and an `[[unroll]]` bought.

**Step 3: launch size.** Each subgroup loops over its share of the rows
(grid-stride) and writes one slot of partial results, which `segsum` adds up.
That makes the number of subgroups (`fusedSubgroups`) a knob, and I swept it at
131,072 × 1,024 (`uv run bench/fusion_slots.py`):

| subgroups | 128 | 256 | 384 | 448 | **512** | 576 | 640 | 768 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| ms/step | 5.32 | 3.31 | 2.74 | 2.69 | **2.69** | 2.75 | 2.81 | 2.80 | 3.27 | 3.08 |

Too few subgroups leave memory idle (not enough reads in flight, chapter 9).
With too many, the time climbs again: each subgroup holds about 60 vector
registers, so only so many fit on the GPU at once, the extras wait for a second
round (the **tail effect**), and every extra slot is more work for `segsum`.
512 sits at the bottom of the valley, at 2.6 to 2.7 ms and about 200 GB/s of X:
about 2.1× the speed of the unfused plan. Chapter 14 has the full table.

My first sweep had a cliff right past 512, with 576 subgroups at 2.91 ms. I
then gave `segsum` 8 threads per column instead of 1, re-ran the sweep, saw no
change, and concluded that the second pass didn't matter. In fact the build had
never recompiled the C runtime: Lake didn't know the runtime embeds the kernels
(`fileTraces` in `lakefile.lean` fixes that). With the new `segsum` really
running, the cliff flattened, and 576 subgroups went from 2.91 to 2.75 ms.
Make sure the code you measure is the code you changed. And treat a result that
seems to show "no effect" with as much suspicion as a surprising one: it can be
just as wrong, and it is much less likely to get checked.

## Build it: fuse `tanh`

Time to teach the planner something. Take a neuron with your `tanh` in place
of the sigmoid, and save this as `python/mine/tanh_neuron.py`:

```python
import numpy as np
from leangrad import Tape, cpu, grad
from leangrad.gpu import vulkan
from leangrad.gpu.backend import Compiled
from leangrad.gradcheck import max_rel_err

B, n = 256, 16
t = Tape()
X, y = t.input("X", (B, n)), t.input("y", (B,))
w, b = t.param("w", (n,)), t.param("b", ())
d = t.sub(t.tanh(t.add(t.matvec(X, w), t.expand(b, (B,)))), y)
loss = t.scale(1 / B, t.sum(t.mul(d, d)))
outputs = [loss, *grad(t, loss, [w, b])]

rng = np.random.default_rng(0)
env = {"X": rng.uniform(-1, 1, (B, n)), "y": rng.uniform(-1, 1, B),
       "w": rng.uniform(-1, 1, n), "b": np.array(0.3)}
compiled = Compiled(vulkan.Backend(0), t, outputs)
print("dispatches, barriers:", compiled.program.stats())
for g in compiled.plan.groups:
    print(g.pretty())
compiled.write(env)
vals = cpu.run(t, env)
print("worst error against the CPU:",
      f"{max(max_rel_err(got, vals[v]) for v, got in zip(outputs, compiled.run())):.1e}")
```

```
$ uv run mine/tanh_neuron.py
dispatches, barriers: (18, 8)
worst error against the CPU: 4.6e-08
```

Correct, and not fused: 18 dispatches, and X is read twice. The planner only
fuses operations it knows to be row-local, and nobody has told it about yours
yet. Teach it, in `python/src/leangrad/gpu/fusion.py`:

1. Two new opcodes, at the end so that the old ones keep their numbers. An
   opcode has 4 bits, so there is room for 16:

   ```python
   CONST, ROW, SCALAR, ADD, SUB, MUL, SCALE, SIGMOID, SIGMOID_BACK, SUM, WEIGHT, TANH, TANH_BACK = range(13)
   ```

2. `"tanh"` and `"tanh_back"` in the set `ROW_LOCAL`.
3. How to print them, in `Instr.__str__`:

   ```python
   TANH: f"r{d} = tanh r{x}",
   TANH_BACK: f"r{d} = r{y} * (1 - r{x} * r{x})",
   ```

4. How to compile them, in `compile_region`:

   ```python
   case "tanh":
       program.append(Instr(TANH, dst, r[0]))
   case "tanh_back":
       program.append(Instr(TANH_BACK, dst, r[0], r[1]))
   ```

And the kernel, `gpu/kernels/rowfused.comp`, must agree on the numbers and know
what they mean:

```glsl
#define OP_TANH 11         // reg[dst] = tanh(reg[x])
#define OP_TANH_BACK 12    // reg[dst] = reg[y] * (1 - reg[x] * reg[x])
```

```glsl
case OP_TANH: reg[dst] = tanh(reg[x]); break;
case OP_TANH_BACK: reg[dst] = reg[y] * (1.0 - reg[x] * reg[x]); break;
```

Run `lake build tape_vk` again, then:

```
$ uv run mine/tanh_neuron.py
dispatches, barriers: (7, 4)
one pass over %0 (256 x 16) computes %10, %19, %20; 11 nodes stay in registers (%4, %5, %6, %7, %8, %9, %14, %15, %16, %17, %18)
  load0 = %3, load1 = %1, load2 = %13
  r0 = %0[row] · %2
  r1 = load0[0]
  r2 = r0 + r1
  r3 = tanh r2
  r4 = load1[row]
  r5 = r3 - r4
  r6 = r5 * r5
  sum0 += r6
  r7 = load2[0]
  r8 = r7 * r5
  r9 = r7 * r5
  r10 = r8 + r9
  r11 = r10 * (1 - r3 * r3)
  sum1 += r11
  g = r11
worst error against the CPU: 2.9e-08
```

Down to 7 dispatches and one pass over X. The planner you extended wrote a new
kernel, forward and backward, for a model nobody had fused before, and the
reference interpreter on the CPU confirms the numbers. All 45 tests still pass.

The XOR network still doesn't fuse: its plan stays at 23 dispatches. Its output
neuron has the right shape, a `matvec` followed by row-local work, but the
gradient that comes back is needed twice, once for v (the output neuron's
weights, chapter 7) and once, through an `outer`, for the hidden layer. So one
of the group's rows is read outside the group, and `selfContained` rejects it.
The rule is right for this kernel, which stores no rows, and item 2 at the end
of this chapter is how you would relax it.

## Compared with PyTorch

`torch.compile` (Inductor) fuses element-wise chains into their neighbours, but
its 5.17 ms is exactly two passes over X at 208 GB/s: the forward and backward
matrix-vector products stay separate kernels. Fusing across the
forward/backward boundary needs the backward on the same graph as the forward,
plus a pass that pairs `X·w` with `Xᵀg`. Our tape has both by construction.
For once, the small, naive design is the one with the advantage. At LLM scale
the same idea gives **FlashAttention** (attention scores never reach memory)
and Liger's **fused linear cross-entropy** (the [tokens × vocab] logits never
reach memory; chapter 26 does a version of it in PyTorch).

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-15).

- **P1.** X is 512 MiB and memory moves 200 GB/s. How long do two passes over X
  take at least, and how long does one?
- **P2.** X has the rows (1, 2) and (3, 4), w = (1, 1), and y = 0. Compute
  Xᵀ·(X·w) in one pass: read a row, compute its z, add z · row to the result, and
  forget the row.
- **I1.** Write P2's pass as a loop for a random `[1000, 8]` matrix, and compare it
  with `X.T @ (X @ w)`.

## Limits, and the exercises they suggest

1. The matrix can have at most 16 × subgroup size columns (1,024 on the
   Radeon, 128 on llvmpipe), because the row lives in registers. Lift the
   limit: stage the row through `shared` memory, or loop over column tiles and
   re-read the row from cache for the accumulation. Measure both.
2. The kernel has no stores. Add an `OP_STORE` so a member can also be an
   output. The fused kernel then writes that one [rows] vector, which is cheap
   compared with re-reading X.
3. A group has one matvec. A 2-class softmax regression has two matvecs on the
   same X: fuse both into one pass, with two dot products per row and two
   accumulators.
4. Fusion must not change results beyond float rounding, and that deserves a
   proof. State it in Lean, over ℝ with Mathlib: evaluating a group's
   row program on each row and summing gives the tape's sums and `matTvec`.
   That's the proof objective in the readme, on a real compiler pass.

## Further reading

- Futamura, "Partial evaluation of computation process: an approach to a compiler-compiler", *Higher-Order and Symbolic Computation* 12, 1999 (a reprint of the 1971 paper). Specializing an interpreter to its program yields a compiler: step 2 above. <https://doi.org/10.1023/A:1010095604496>
- Dao et al., "FlashAttention: fast and memory-efficient exact attention with IO-awareness", 2022. Fusion at LLM scale. <https://arxiv.org/abs/2205.14135>
