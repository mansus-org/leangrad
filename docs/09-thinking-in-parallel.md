# 9. Thinking in parallel: work, span and limits

**Code:** you will use [`python/src/leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) as a library
(in Lean: [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean)).

A GPU has thousands of lanes (the Radeon 8060S of chapter 8 has 2,560), but a
computation moved onto one does not always run thousands of times faster, and
sometimes it runs no faster at all. You can tell which case you are in before
writing any code, with a handful of ideas, most of them from papers published
between 1967 and 1988 (see Further reading).

## Work and span

Draw a computation as a graph: a node for each step, an arrow when one step
needs another's result. If every step takes one unit of time, two numbers
describe it:

- **Work** W is the total number of steps: the time on one processor.
- **Span** S is the number of steps on the longest chain of arrows: the time on
  infinitely many processors. No machine can beat it, because each step in the
  chain has to wait for the one before.

W/S is the **parallelism**: the largest speedup the computation allows. On P
processors, a schedule that keeps them busy whenever some step is ready to run
finishes within

    max(W/P, S)  ≤  time  ≤  W/P + S

The lower bound holds for any schedule: P processors do at most P steps per
unit of time, and nothing beats the span. The upper bound is Brent's theorem,
and its proof sorts the units of time into two kinds. In some, all P processors
are busy, and there can be at most W/P of those before the work runs out. In
the others, some processor is idle, which happens only when every ready step is
already running, so the longest chain still to do gets one step shorter; there
can be at most S of those. Add the two counts and you have W/P + S.

When W/P is much larger than S, more processors help almost perfectly. Once S
dominates, the extra processors sit idle while the longest chain finishes one
step at a time, and the only cure is a different *algorithm*.

## Adding up numbers

Add 8 numbers the obvious way, `s = s + x[i]`, and each step waits for the
previous one: W = 7, S = 7, no parallelism at all. Adding them in pairs
instead, then the pairs in pairs and so on, gives a tree with the same 7
additions and a span of 3. A knockout tournament has the same shape: 8 players
need 7 matches to leave one winner, since each match knocks out one player, but
those matches fit into 3 rounds.

<!-- figure: reduce | A tree reduction of 8 numbers, as sum.comp does it in shared memory. In each round, thread t adds the value half a row away into its own, then all threads wait at a barrier. log₂ 8 = 3 rounds. -->

Each round halves the field, so for n numbers the span falls from n − 1 to
log₂ n, the number of halvings that take n down to 1 (for a million numbers,
from a million steps to 20). The work didn't shrink at all. The same additions
were only regrouped, which is allowed because addition is associative,
(a + b) + c = a + (b + c). In floating point it nearly is, and chapter 6 told
you what "nearly" costs: the parallel sum differs from the sequential one in its
last digits.

The chain of 7 in the obvious loop came from the code, which updates one
variable, `s`, in place. A loop whose steps depend on each other is often
sequential only in the way somebody happened to write it, so before you accept
a long span, find out where the dependence comes from.

Here are the building blocks of a neural network, counting multiply-adds:

| operation | work | span | parallelism |
|---|---|---|---|
| element-wise on n entries | n | 1 | n |
| sum of n entries | n − 1 | log₂ n | about n / log₂ n |
| `[m, n]` matrix × vector | m·n | 1 + log₂ n | about m·n / log₂ n |
| product of two n × n matrices | n³ | 1 + log₂ n | about n³ / log₂ n |

In both products, all the multiplications can happen in one step, and then
each entry of the result is a sum of n numbers: a tree of log₂ n more steps.

The parallelism is enormous in every row, which is why this field runs on
GPUs, and it got that large by selection: architectures that don't parallelize
well lose to those that do, and the transformer replaced networks that read
text one word after another, whose span grows with the length of the text
(chapter 19).

## The part that doesn't speed up

Suppose a fraction f of a program's time can't be parallelized. Call the time
on one processor 1. With P processors for the rest, the sequential part still
takes f, and the rest takes (1 − f)/P. The speedup is the old time divided by
the new:

    1 / (f + (1 − f)/P)

which never exceeds 1/f, however large P is. This is **Amdahl's law**, and it
is harsh. If 5% is sequential, the 40 compute units of the 8060S give you 13.6
times. Infinitely many give 20, which is less than 1.5 times what those 40
already manage. For a GPU, the
sequential part is usually the CPU's share: preparing launches, waiting,
copying. That's why chapter 11 works so hard to get it out of the training
loop.

**Gustafson's law** is the cheerful reading of the same facts. Give people a
bigger machine and they bring a bigger problem, and the sequential part often
stays the same size while the parallel part grows. Chapter 14 shows both laws
at once: on 16 rows of data the GPU loses to numpy, on 262,144 rows it wins by
12 times, and the overhead is the same in both.

## Latency, throughput and Little's law

Latency (chapter 8) is how long one thing takes; **throughput** is how many
finish per second. A CPU is built to keep the first small, a GPU to keep the
second large, and **Little's law** connects them:

    amount in flight = throughput × latency

Each thing stays in flight for one latency, so the things in flight at any
moment are the ones that started during the last latency, and at a steady rate
that is throughput × latency of them. The argument never says what the things
are, so the law holds for any queue, the requests waiting in a memory
controller included.

Suppose a read takes 500 nanoseconds to come back and you want 200 GB/s, about
what the 8060S manages in practice. (The 500 ns is a round number to show the
arithmetic, not something I measured.) Then 200 GB/s × 500 ns = 100 KB must be
on its way *at every moment*. One thread that asks for 4 bytes and waits would
get 8 MB/s. The only way to use a GPU's memory is to have tens of thousands of
reads outstanding at once (100 KB is 25,000 floats), and that is the real
reason a GPU wants so many threads. They are there to wait in parallel, and the
computing they do is almost incidental.

## Build it: the span of a training step

Work and span apply at every scale. At the largest, each step is a whole kernel
and the graph is our tape, and the two numbers say how parallel the
perceptron's training step is. Save this as `python/mine/span.py`:

```python
import sys
sys.path.insert(0, "examples")                   # for examples/perceptron.py
from perceptron import perceptron
from leangrad import grad
from leangrad.gpu.plan import plan

t, loss, params = perceptron(256, 16)
outputs = [loss, *grad(t, loss, params)]

def levels(dispatches):
    """level(d) = 1 + the deepest level among the dispatches it reads from."""
    level = {}                                   # buffer -> level of its writer
    for d in dispatches:                         # already in a valid order
        out, *inputs = d.buffers                 # binding 0 is the one it writes
        level[out] = 1 + max((level.get(b, 0) for b in inputs), default=0)
    return level

ds = plan(t, outputs, fuse=False, subgroup_size=64).dispatches
level = levels(ds)
for n in range(1, max(level.values()) + 1):
    print(n, " ".join(d.kernel for d in ds if level[d.buffers[0]] == n))
print(f"work {len(ds)}, span {max(level.values())}, parallelism {len(ds) / max(level.values()):.1f}")
```

`plan` turns the tape into kernel launches (the code's `dispatches`), and
chapter 13 explains how. Here we only need its list: each launch names the
buffer it writes and the ones it reads, and `levels` finds the longest chain.

```
$ uv run mine/span.py
1 matvec expand fill
2 add scale
3 sigmoid expand
4 sub
5 mul mul mul
6 sum add
7 scale sigmoid_back
8 sum mattvec_partial
9 segsum
work 18, span 9, parallelism 2.0
```

Eighteen launches in a chain nine long: between launches there is very little
parallelism, two launches at a time on average. Almost all of the parallelism
is *inside* each launch, spread over the 256 rows of X. The coming chapters
take their rule from this: launch few, large kernels, and make the waits
between them cheap.

You also just wrote a scheduler. Everything on one line of its output can run
at the same time, and the GPU has to wait only between lines, 8 times in all;
chapter 13's planner finds exactly these levels.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-9).

- **P1.** You add 8 numbers in a tree: pairs first, then pairs of sums. What are
  the work and the span? And for 1,024 numbers?
- **P2.** 5% of a program is sequential. What speedup do 64 lanes give? And
  infinitely many?
- **P3.** Memory answers after 300 ns, and you want 500 GB/s. How many bytes must
  be on their way at any moment? How many 64-byte cache lines is that?
- **I1.** `needs = {"a": [], "b": [], "c": ["a", "b"], "d": ["c"], "e": ["a"],
  "f": ["d", "e"]}` says what each task waits for. Find the levels by hand, then
  write a loop that finds them. What are the work and the span?

## Exercises

1. Change `span.py` to use `fuse=True`. What are the work and the span now, and
   where did eleven launches go?
2. Print the levels for your XOR network of chapter 7. Which parts of the
   forward and backward passes overlap?
3. The running sums of a list (1, 3, 6, 10 from 1, 2, 3, 4) look hopelessly
   sequential. Find a way to compute them with span about log₂ n. (Look up
   "prefix sum" or "scan" when you give up.)
4. At what fraction f does Amdahl's law cap the 8060S's 2,560 lanes at a
   speedup of 100?

## Further reading

- Brent, "The Parallel Evaluation of General Arithmetic Expressions", *Journal of the ACM* 21, 1974. <https://doi.org/10.1145/321812.321815>
- Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities", AFIPS Spring Joint Computer Conference, 1967. <https://doi.org/10.1145/1465482.1465560>
- Gustafson, "Reevaluating Amdahl's law", *Communications of the ACM* 31, 1988. <https://doi.org/10.1145/42411.42415>
- McCool, Robison and Reinders, *Structured Parallel Programming: Patterns for
  Efficient Computation*, Morgan Kaufmann, 2012. The patterns of this chapter,
  in depth.
