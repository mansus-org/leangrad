# 6. From tape to GPU work: lowering and scheduling

**Read:** `LeanGrad/Gpu/Plan.lean` (what to run), then `LeanGrad/Gpu/Backend.lean`
(handing it to a GPU API: `compile`, `Compiled`); twins `leangrad/gpu/plan.py`,
`leangrad/gpu/backend.py`.
**Run:** `lake exe perceptron --fuse=off` prints the plan's size: 22
buffers, 18 dispatches, 8 barriers.

## Lowering

`Plan.ofTape` turns each node into GPU work (`lowerNode`):

- `input`/`param` → nothing. The host writes their buffers.
- element-wise ops, `expand`, `fill` → one dispatch, one thread per element.
- `sum` → one single-workgroup reduction.
- `matvec` → one dispatch, one subgroup per row.
- `matTvec` → two dispatches (partials, then `segsum`) plus a scratch buffer.

Every node gets its own float32 buffer. That's wasteful (exercise 1), but it
makes the tape **SSA on the GPU too**: every buffer is written by exactly one
dispatch, once per run. Two consequences make the rest of this lesson simple:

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
barrier rule (lesson 4: insert one only before touching a freshly written
buffer) puts **one barrier before each level after the first**. The unfused
perceptron has 18 dispatches on 9 levels (0 to 8), hence 8 barriers.

The levels are computed by relaxation (repeat until nothing changes) rather
than in tape order, because fused groups are emitted out of tape order. A
group's inputs can have higher node ids than some of its consumers.

## How this compares

This is a tiny version of what every ML compiler does: XLA's buffer
assignment and scheduling, Inductor's scheduler, TVM's Relay → TIR lowering.
The real ones add the things in the exercises.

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
