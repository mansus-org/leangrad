# 9. Thinking in parallel: work, span and limits

**Code:** you will use [`python/src/leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) as a library
(in Lean: [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean)).

A GPU has thousands of lanes. How much faster can it make a given computation?
Not always thousands of times, and sometimes not at all, and it would be nice
to know which before writing any code. A handful of old ideas will tell you.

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
and the argument is short. In each unit of time, either all P processors are
busy, which can happen at most W/P times before the work runs out, or some
processor is idle. One is idle only when every ready step is already running,
so the longest chain still to do gets one step shorter, and that can happen at
most S times.

When W/P is much larger than S, more processors help almost perfectly. When S
dominates, the extra processors stand around (the span doesn't care how many
you hired), and the only cure is a different *algorithm*.

## Adding up numbers

Add 8 numbers the obvious way, `s = s + x[i]`, and each step waits for the
previous one: W = 7, S = 7, no parallelism at all. Add them in pairs instead,
then the pairs in pairs, and so on, like the rounds of a knockout tournament,
and you get a tree: W is still 7, but S is 3.

<!-- figure: reduce | A tree reduction of 8 numbers, as sum.comp does it in shared memory. In each round, thread t adds the value half a row away into its own, then all threads wait at a barrier. log₂ 8 = 3 rounds. -->

Each round halves the field, so for n numbers the span falls from n − 1 to
log₂ n, the number of halvings that take n down to 1: from a million steps to
20. The work didn't shrink at all. The same additions were only regrouped,
which is allowed because addition is associative, (a + b) + c = a + (b + c).
In floating point it nearly is, and chapter 6 told you what "nearly" costs: the
parallel sum differs from the sequential one in its last digits.

Keep an eye out for this. A loop whose steps depend on each other is often
sequential only in the way somebody happened to write it.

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
GPUs. And it isn't parallel by luck. Architectures that don't parallelize well
lose to those that do: the transformer replaced
networks that read text one word after another, whose span grows with the
length of the text (chapter 19).

## The part that doesn't speed up

Suppose a fraction f of a program's time can't be parallelized. Call the time
on one processor 1. With P processors for the rest, the sequential part still
takes f, and the rest takes (1 − f)/P. The speedup is the old time divided by
the new:

    1 / (f + (1 − f)/P)

which never exceeds 1/f, however large P is. This is **Amdahl's law**, and it
is harsh. If 5% is sequential, 40 compute units give you 13.6 times, and
infinitely many (good luck with the power bill) give 20. For a GPU, the
sequential part is usually the CPU's share: preparing launches, waiting,
copying. That's why chapter 11 works so hard to get it out of the training
loop.

**Gustafson's law** is the cheerful reading of the same facts. Give people a
bigger machine and they bring a bigger problem, and the sequential part often
stays the same size while the parallel part grows. Chapter 14 shows both laws
at once: on 16 rows of data the GPU loses to numpy, on 262,144 rows it wins by
12 times, and the overhead is the same in both.

## Latency, throughput and what's in flight

Latency (chapter 8) is how long one thing takes; **throughput** is how many
finish per second. A CPU is built to keep the first small, a GPU to keep the
second large, and **Little's law** connects them:

    amount in flight = throughput × latency

Why? Each thing stays in flight for one latency, so the things in flight at any
moment are the ones that started during the last latency, and at a steady rate
that is throughput × latency of them. It holds for any queue, from a
supermarket checkout to a memory controller.

Now put numbers in. If a read takes 500 nanoseconds to come back and you want
200 GB/s, then 200 GB/s × 500 ns = 100 KB must be on its way *at every moment*.
One thread that asks for 4 bytes and waits would get 8 MB/s. The only way to
use a GPU's memory is to have tens of thousands of reads outstanding at once
(100 KB is 25,000 floats), and that is the real reason a GPU wants so many
threads: to wait in parallel. The computing is almost incidental. (500 ns is a
round number to show the arithmetic, not something I measured.)

## Build it: the span of a training step

These ideas work at every scale. At the largest, the steps are whole kernels
and the graph is our tape, so let's ask how parallel the perceptron's training
step is. Save this as `python/mine/span.py`:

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

`plan` turns the tape into kernel launches, and chapter 13 explains how. Here we
only need its list: each launch names the buffer it writes and the ones it
reads, and `levels` finds the longest chain.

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
parallelism, two launches at a time on average. Almost all of it lives
*inside* each launch, spread over the rows of X. If you carry one rule from
this into the coming chapters, make it this one: launch few, large kernels, and
make the waits between them cheap.

You also just wrote a scheduler, possibly without noticing. Everything on one
line can run at the same time, and the GPU has to wait only between lines,
8 times; chapter 13's planner finds exactly these levels.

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
4. At what fraction f does Amdahl's law cap 2,560 lanes at a speedup of 100?

## Further reading

- Brent, "The Parallel Evaluation of General Arithmetic Expressions", *Journal of the ACM* 21, 1974. <https://doi.org/10.1145/321812.321815>
- Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities", AFIPS Spring Joint Computer Conference, 1967. <https://doi.org/10.1145/1465482.1465560>
- Gustafson, "Reevaluating Amdahl's law", *Communications of the ACM* 31, 1988. <https://doi.org/10.1145/42411.42415>
- McCool, Robison and Reinders, *Structured Parallel Programming: Patterns for
  Efficient Computation*, Morgan Kaufmann, 2012. The patterns of this chapter,
  in depth.
