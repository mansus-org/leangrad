# 13. From a tape to GPU work

**Read:** the planner (what to run), then the backend (handing it to a GPU API).
**Run:** `lake exe perceptron --fuse=off` prints the plan's size: 22
buffers, 18 dispatches, 8 barriers. In Python: `uv run examples/perceptron.py --no-fuse`.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean) (`lowerNode`, `prune`, `byLevel`, `Plan.ofTape`); [`LeanGrad/Gpu/Backend.lean`](../LeanGrad/Gpu/Backend.lean) (`compile`, `Compiled`)
- **Python:** [`python/src/leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) (`lower_node`, `prune`, `by_level`, `plan`); [`python/src/leangrad/gpu/backend.py`](../python/src/leangrad/gpu/backend.py) (`Compiled`)

`Plan.ofTape` (`plan` in Python) turns a tape into a **plan**: a list of
buffers and a list of dispatches (kernel launches). It is a tiny compiler, and
I wrote it the way I find compilers easiest to read: a few small steps, with
one function for each.

## Lowering

Fusion, when it is on, runs first and takes some nodes over; it gets chapter
15 to itself. Every other node goes through `lowerNode`, which turns it into
GPU work:

- `input`/`param` → nothing. The host writes their buffers.
- element-wise ops, `expand`, `fill` → one dispatch, one thread per element.
- `sum` → one single-workgroup reduction.
- `matvec` → one dispatch, one subgroup per row.
- `matTvec` → two dispatches (partials, then `segsum`) plus a scratch buffer.

Every node gets its own float32 buffer. That's wasteful (*Orders and
lifetimes* measures the waste on the tiny transformer of chapter 20, and
exercise 1 removes it), but it makes the tape **SSA on the GPU too** (static
single assignment, chapter 4): every buffer is written by exactly one
dispatch, once per run. I put up with the waste because that one property
keeps the rest of this chapter simple.

Two dispatches that touch the same buffer form a **hazard**, a pair whose
order matters, and there are three kinds: read-after-write (the second reads
what the first wrote), write-after-read (the second overwrites what the first
still has to read) and write-after-write. With one writer per
buffer and one write per run, the last two can't happen inside a run, so
read-after-write is the only hazard left. And "who writes buffer b?" has
exactly one answer (`writers`), so finding a dispatch's dependencies is a
lookup.

## Dead code (`prune`)

Start from the requested outputs, walk back through the writers, and keep
only the dispatches you reach. For the perceptron this changes nothing,
because everything is needed. Pruning pays off after fusion, which leaves
broadcasts and intermediate rows unused, and it is what lets you ask for fewer
outputs (exercise 3).

## Dependency levels (`byLevel`)

level(d) = 1 + the deepest level among the writers of d's inputs, and level 0
holds the dispatches that read only host data. (It is the `levels` function
you wrote in chapter 9, counting from 0.) Dispatches on one level never depend
on each other, so sorting by level groups independent dispatches together, and
the runtime's barrier rule (chapter 11: insert one only before touching a
freshly written buffer) then puts **one barrier before each level after the
first**. The unfused perceptron has 18 dispatches on 9 levels (0 to 8), hence
8 barriers.

The planner computes the levels by relaxation (repeat until nothing changes)
rather than in one pass in tape order, because fused groups are emitted out of
tape order: a group's inputs can have higher node ids than some of its
consumers.

<!-- figure: levels | The unfused perceptron step as the planner orders it: 18 dispatches on 9 dependency levels, with a barrier only between levels. -->

`compile` (the class `Compiled` in Python) then records the plan on a backend once, and
`Compiled.run` replays it.

## Build it: read a plan

To see what the planner makes of your XOR network from chapter 7, start
`uv run python` in `python/` and type:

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

It prints 23 dispatches, of which these are the first four and the last five:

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
  1065353216 is the float 1.0 in disguise: arguments are 32-bit integers, so
  floats travel as their bits (chapter 11's warm-up met the same number).
- Your `tanh_back` reads buffer 5, the *output* of `tanh`, as you designed it.
- `mattvec_partial` writes buffer 27, a scratch buffer that is no node of the
  tape, and `segsum` adds it up into node 24.
- The last line is Xᵀ·G, the gradient of W. Its G is buffer 25, which
  `tanh_back` writes on the line before, because the chain rule can only reach
  W by going back through `tanh` first.

## Orders and lifetimes

The levels are one answer to an old question: given what depends on what, in
which order can things be done? (Socks before shoes, trousers before shoes,
and socks and trousers in whichever order you like.) Any order that puts each
step after everything it reads is a **topological order**, and one exists
exactly when there is no cycle. A tape has none by construction, because a
node can only name earlier nodes. For a graph that comes from elsewhere there
is Kahn's method: run whatever has nothing left to wait for, cross it off the
list of every step that reads it, and repeat. If steps are left over at the
end, they form a cycle.

There are usually many valid orders. They give the same numbers and need the
same work, but they differ in how many barriers they need and in how long each
result has to be *kept*, and the second difference is about memory. A buffer
is alive from the level that writes it to the last level that reads it, and
two buffers that are never alive at the same time could share the same memory.

The orders of a small graph can be listed in full. The program below reuses
chapter 11's `barriers.py` for the barrier rule and takes four independent
dispatches, `y1` to `y4`, that a chain of three sums combines. For each order it
counts the barriers and the most buffers alive at once. It ends with Kahn's
method. Save it as `python/mine/kahn.py`:

```python
from collections import Counter
from barriers import barriers

reads = {"y1": ["a"], "y2": ["a"], "y3": ["a"], "y4": ["a"], "s1": ["y1", "y2"], "s2": ["s1", "y3"], "s3": ["s2", "y4"]}

def orders(done=()):
    """Every valid order: any step whose inputs are already done may come next."""
    if len(done) == len(reads):
        yield done
    for step in reads:
        if step not in done and all(r in done or r not in reads for r in reads[step]):
            yield from orders(done + (step,))

def peak(order):
    """Most buffers alive at once: from the step that writes one to the last step that reads it."""
    last = {s: max((i for i, d in enumerate(order) if s in reads[d]), default=len(order)) for s in order}
    return max(sum(order.index(s) <= i <= last[s] for s in order) for i in range(len(order)))

def kahn(needs):
    """Run what has nothing left to wait for, cross it off the others' lists, repeat."""
    left, order = {s: set(n) for s, n in needs.items()}, []
    while ready := [s for s, n in left.items() if not n]:
        order.append(ready[0])
        del left[ready[0]]
        for n in left.values():
            n.discard(order[-1])
    return order, sorted(left)

if __name__ == "__main__":
    every = list(orders())
    print(f"{len(every)} valid orders of the {len(reads)} steps")
    for order in (min(every, key=peak), max(every, key=peak)):
        print(f"alive at most {peak(order)}, {len(barriers(order, reads))} barriers: {' '.join(order)}")
    print("orders by (barriers, alive):", sorted(Counter((len(barriers(o, reads)), peak(o)) for o in every).items()))
    print(kahn({"socks": set(), "trousers": set(), "shoes": {"socks", "trousers"}}))
    print(kahn({"a": {"c"}, "b": {"a"}, "c": {"b"}, "d": set()}))
```

```
$ uv run mine/kahn.py
48 valid orders of the 7 steps
alive at most 3, 3 barriers: y1 y2 s1 y3 s2 y4 s3
alive at most 5, 3 barriers: y1 y2 y3 y4 s1 s2 s3
orders by (barriers, alive): [((3, 3), 2), ((3, 4), 22), ((3, 5), 24)]
(['socks', 'trousers', 'shoes'], [])
(['d'], ['a', 'b', 'c'])
```

There are 48 valid orders, and all of them need 3 barriers: the chain of sums
forces them. The memory differs: from 3 buffers alive at once, when each `y` is
added in as soon as it exists, to 5, when all four are computed first. Kahn's
method puts socks and trousers before shoes, and on a cycle it stops with the
steps it could not run: `d` has nothing to wait for, `a`, `b` and `c` wait for
each other.

How much memory would sharing save? To measure it, put this in
`python/mine/reuse.py`. It plans the tiny transformer of chapter 20, then
walks through the levels handing out memory greedily: each new buffer gets the
smallest free piece that fits, and a piece is free again from the level after
its buffer's last read.

```python
from leangrad import Tape, grad
from leangrad import transformer as tf
from leangrad.gpu.plan import plan

t = Tape()
_, loss, nodes = tf.build(t, tf.Config(vocab=164), 128)
outputs = [loss, *grad(t, loss, list(nodes.values()))]
p = plan(t, outputs, subgroup_size=64)

level, last = {}, {}                             # when a buffer is written, and last read
for d in p.dispatches:
    out, *inputs = d.buffers
    level[out] = 1 + max((level.get(b, 0) for b in inputs), default=0)
    for b in inputs:
        last[b] = max(last.get(b, 0), level[out])
end = max(level.values()) + 1
last.update({v: end for v in outputs})           # the host reads these at the end

free, slots, slot_of = [], [], {}                # slots: the size of each piece of memory
for now in range(1, end):
    for b in [b for b in level if level[b] == now]:
        fits = [s for s in free if slots[s] >= p.sizes[b]]
        if fits:
            s = min(fits, key=lambda s: slots[s])     # the smallest free slot that fits
            free.remove(s)
        else:
            s = len(slots)
            slots.append(p.sizes[b])
        slot_of[b] = s
    free += [slot_of[b] for b in level if last[b] == now]  # free again from the next level on

mib = lambda floats: floats * 4 / 2**20
print(f"{len(level)} buffers on {end - 1} levels: {mib(sum(p.sizes[b] for b in level)):.1f} MiB")
live = [sum(p.sizes[b] for b in level if level[b] <= n <= last[b]) for n in range(1, end)]
print(f"alive at the same time, at most: {mib(max(live)):.1f} MiB, on level {live.index(max(live)) + 1}")
print(f"after reuse: {len(slots)} pieces, {mib(sum(slots)):.1f} MiB")
```

```
$ uv run mine/reuse.py
296 buffers on 97 levels: 8.1 MiB
alive at the same time, at most: 2.0 MiB, on level 52
after reuse: 76 pieces, 2.3 MiB
```

(These are the buffers that kernels write. The weights and the inputs come on
top.)

One buffer per node uses three and a half times as much memory as the greedy
rule. With this order, no sharing scheme can go below the 2.0 MiB that are
alive at the same time, and the greedy rule's 2.3 MiB is within about 15% of
that. Now look at *where* the peak is: level 52 of 97. The loss is on level
42, so the peak comes just after the turn, when the forward pass has produced
everything it will and the backward pass has used little of it yet. This is
the memory problem of training, and the 2.0 MiB puts a number on it; chapter
21's *activation checkpointing* attacks exactly this peak. Generating text has
no backward pass, so it doesn't have this problem.

## ML compilers

The planner in this chapter does, in miniature, what every ML compiler does:
XLA's buffer assignment and scheduling, Inductor's scheduler, TVM's lowering
of Relay to TIR. The real ones add, among other things, everything in the
exercises below.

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

1. `reuse.py` only counts. Make the backend do it: give
   buffers with disjoint lifetimes the same memory. The SSA property breaks,
   and now you need barriers for write-after-read hazards too. Extend the
   runtime's hazard tracking to reads, and check with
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
- Kahn, "Topological sorting of large networks", *Communications of the ACM* 5, 1962. <https://doi.org/10.1145/368996.369025>
