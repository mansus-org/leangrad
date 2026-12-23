# 13. From a tape to GPU work

**Read:** the planner (what to run), then the backend (handing it to a GPU API).
**Run:** `lake exe perceptron --fuse=off` prints the plan's size: 22
buffers, 18 dispatches, 8 barriers. In Python: `uv run examples/perceptron.py --no-fuse`.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean) (`lowerNode`, `prune`, `byLevel`, `Plan.ofTape`); [`LeanGrad/Gpu/Backend.lean`](../LeanGrad/Gpu/Backend.lean) (`compile`, `Compiled`)
- **Python:** [`python/src/leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) (`lower_node`, `prune`, `by_level`, `plan`); [`python/src/leangrad/gpu/backend.py`](../python/src/leangrad/gpu/backend.py) (`Compiled`)

`Plan.ofTape` (`plan` in Python) turns a tape into a **plan**: buffers and
kernel launches. It works in small steps, each its own function.

## Lowering

`Plan.ofTape` turns each node into GPU work (`lowerNode`):

- `input`/`param` → nothing. The host writes their buffers.
- element-wise ops, `expand`, `fill` → one dispatch, one thread per element.
- `sum` → one single-workgroup reduction.
- `matvec` → one dispatch, one subgroup per row.
- `matTvec` → two dispatches (partials, then `segsum`) plus a scratch buffer.

Every node gets its own float32 buffer. That's wasteful (exercise 1), but it
makes the tape **SSA on the GPU too**: every buffer is written by exactly one
dispatch, once per run. Two consequences make the rest of this chapter simple:

- No write-after-read or write-after-write hazards inside a run. The only
  hazard left is read-after-write.
- "Who writes buffer b?" has one answer (`writers`), so dependencies are easy
  to compute.

## Dead code (`prune`)

Start from the requested outputs, walk back through the writers, and keep
only the dispatches you reach. It costs nothing for the perceptron, where
everything is needed. It matters with fusion, which leaves broadcasts and
intermediate rows unused, and it lets you request fewer outputs.

## Dependency levels (`byLevel`)

level(d) = 1 + the deepest level among the writers of d's inputs; level 0
reads only host data. Dispatches on one level never depend on each other.
Sorting by level groups independent dispatches together, so the runtime's
barrier rule (chapter 11: insert one only before touching a freshly written
buffer) puts **one barrier before each level after the first**. The unfused
perceptron has 18 dispatches on 9 levels (0 to 8), hence 8 barriers.

The levels are computed by relaxation (repeat until nothing changes) rather
than in tape order, because fused groups are emitted out of tape order. A
group's inputs can have higher node ids than some of its consumers.

<!-- figure: levels | The unfused perceptron step as the planner orders it: 18 dispatches on 9 dependency levels, with a barrier only between levels. -->

`compile` (the class `Compiled` in Python) then records the plan on a backend once, and
`Compiled.run` replays it.

## Build it: read a plan

You can print what the planner made of your XOR network. In `python/`, start
`uv run python` and type:

```python
import sys; sys.path.insert(0, "mine")
from leangrad import grad
from leangrad.gpu.plan import plan
from xor import build

t, loss, p, params = build(hidden=True)
outputs = [loss, *grad(t, loss, list(params.values()))]
for d in plan(t, outputs, fuse=True, subgroup_size=64).dispatches:
    print(d.kernel, d.buffers, d.push, d.groups)
```

It prints 23 launches. These are the first and the last few:

```
matmul (4, 0, 3) (4, 4, 3, 0) 1
expand (8, 2) (0, 4, 0, 0) 1
fill (15,) (0, 1, 0, 1065353216) 1
tanh (5, 4) (0, 16, 0, 0) 1
…
outer (23, 21, 6) (4, 4, 0, 0) 1
mattvec_partial (27, 5, 21) (4, 4, 512, 0) 1
segsum (24, 27) (1, 4, 0, 4) 1
tanh_back (25, 5, 23) (0, 16, 0, 0) 1
matmul_tn (26, 0, 25) (3, 4, 4, 0) 1
```

Read a line as: kernel, buffers (the output first), arguments, workgroups.

- `matmul (4, 0, 3)` writes node 4 from nodes 0 and 3: X·W.
- `fill` is the 1.0 that starts the backward pass, ∂L/∂L. The strange
  1065353216 is the float 1.0 seen as an integer: arguments are 32-bit integers,
  so floats travel as their bits.
- Your `tanh_back` reads buffer 5, the *output* of `tanh`, as you designed it.
- `mattvec_partial` writes buffer 27, a scratch buffer that is no node of the
  tape, and `segsum` adds it up into node 24.
- The last line is Xᵀ·G, the gradient of W, one step behind `tanh_back`: the
  chain rule, visible in the order of the work.

## How this compares

This is a tiny version of what every ML compiler does: XLA's buffer
assignment and scheduling, Inductor's scheduler, TVM's Relay → TIR lowering.
The real ones add the things in the exercises.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-13).

- **P1.** Linear regression, as dispatches: z = X·w; d = z − y; s = d·d;
  L = sum(s); g = Xᵀ·d. Give each its level. How many barriers does the plan need?
- **P2.** In P1, which level is the last to read z? Which later result has the
  same shape and could reuse its memory?
- **I1.** Write `needed(outputs, inputs)`, the idea behind `prune`: walk back from
  the outputs and collect what they need. Which of the five dispatches remain if
  only g is an output?

## Exercises

1. **Memory planning.** Compute each buffer's lifetime (from its writer's
   level to its last reader's level) and pack buffers with disjoint lifetimes
   into the same memory. The SSA property breaks: now you need WAR barriers.
   Extend the runtime's hazard tracking to reads, and check with
   `uv run --group test pytest`. How much memory does the perceptron save?
2. Level order isn't the only valid order. Write a scheduler that runs each
   `segsum` as late as possible. Does the barrier count change?
3. Add `outputs` that skip the loss: train with only `dw, db` as outputs and
   check that `prune` removes the loss's dispatches.

## Further reading

- Cytron, Ferrante, Rosen, Wegman and Zadeck, "Efficiently computing static single assignment form and the control dependence graph", *ACM TOPLAS* 13(4), 1991. The paper behind SSA. <https://doi.org/10.1145/115372.115320>
- Chen et al., "TVM: an automated end-to-end optimizing compiler for deep learning", OSDI 2018. <https://arxiv.org/abs/1802.04799>
- Ansel et al., "PyTorch 2: faster machine learning through dynamic Python bytecode transformation and graph compilation", ASPLOS 2024. How `torch.compile` and Inductor work. <https://doi.org/10.1145/3620665.3640366>
- OpenXLA, the XLA compiler's documentation. <https://openxla.org/xla>
