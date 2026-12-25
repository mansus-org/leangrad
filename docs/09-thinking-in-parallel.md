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

The bound can be tried on a graph with nothing special about it. This program
invents one of 400 steps, each waiting for up to two earlier ones, finds its work
and span, and then schedules it greedily on P processors: in every unit of time
it runs up to P of the steps that are ready. Save it as `python/mine/brent.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
needs = [sorted(set(rng.integers(0, i, 2))) if i else [] for i in range(400)]   # step i waits for up to two earlier steps

level = []
for i, deps in enumerate(needs):
    level.append(1 + max((level[d] for d in deps), default=0))
work, span = len(needs), max(level)

def finish(processors):
    """Greedy schedule: in every unit of time, run up to `processors` steps whose inputs are done."""
    done, time = set(), 0
    while len(done) < work:
        ready = [i for i in range(work) if i not in done and all(d in done for d in needs[i])]
        done |= set(ready[:processors])
        time += 1
    return time

if __name__ == "__main__":
    print(f"work {work}, span {span}, parallelism {work / span:.1f}")
    print("processors   lower bound   time   upper bound")
    for P in (1, 2, 4, 8, 16, 64, 1024):
        lower, upper = max(work / P, span), work / P + span
        print(f"{P:10d} {lower:13.1f} {finish(P):6d} {upper:13.1f}")
```

```
$ uv run mine/brent.py
work 400, span 19, parallelism 21.1
processors   lower bound   time   upper bound
         1         400.0    400         419.0
         2         200.0    201         219.0
         4         100.0    102         119.0
         8          50.0     53          69.0
        16          25.0     30          44.0
        64          19.0     19          25.2
      1024          19.0     19          19.4
```

<!-- figure: c09-brent | Time to finish a random graph of 400 steps (work 400, span 19) on P processors, with both bounds of the text. The measured times (dots) stay between the bounds; they follow W/P while processors are scarce and flatten at the span. -->

The work is 400 and the span 19, so no number of processors can finish in fewer
than 19 units of time or use more than about 21 of them well. Every time sits
between the bounds. With few processors it follows W/P; 64 are already at the
span, and 1,024 take just as long.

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

Rounds are easy to see in code. Save this as `python/mine/tree.py`. Its first half
is the figure's 8 numbers, and its second half a million:

```python
import numpy as np

def halve(x):
    """One round: entry t adds the entry half a row away."""
    h = len(x) // 2
    return x[:h] + x[h:]

if __name__ == "__main__":
    x = np.arange(1.0, 9.0)
    print("round 0:", x)
    for r in (1, 2, 3):
        x = halve(x)
        print(f"round {r}:", x)

    data = np.random.default_rng(0).uniform(0, 1, 2**20).astype(np.float32)
    exact, tree, rounds = data.astype(np.float64).sum(), data, 0
    while len(tree) > 1:
        tree, rounds = halve(tree), rounds + 1
    in_order = np.cumsum(data)[-1]
    print(f"{len(data):,} numbers: {len(data) - 1:,} additions in a row, or {rounds} rounds")
    print(f"error of the sum in float32: {abs(in_order - exact) / exact:.0e} in a row, {abs(tree[0] - exact) / exact:.0e} in a tree")
```

```
$ uv run mine/tree.py
round 0: [1. 2. 3. 4. 5. 6. 7. 8.]
round 1: [ 6.  8. 10. 12.]
round 2: [16. 20.]
round 3: [36.]
1,048,576 numbers: 1,048,575 additions in a row, or 20 rounds
error of the sum in float32: 1e-05 in a row, 6e-08 in a tree
```

Eight numbers take 3 rounds, and 1,048,576 take 20, against more than a million
additions in a row. The tree is also the more accurate sum, because it adds
numbers of similar size to each other, where the sum in a row adds each small
number to a total that has grown large. In float32 the tree's error is 6e-08 and
the other's 1e-05: with a million terms the two sums differ in much more than
the last digit.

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

The formula is one line, and its table is worth printing once. Save it as
`python/mine/amdahl.py`:

```python
def speedup(f, P):
    """Amdahl's law: a fraction f of the time stays sequential, the rest is shared by P processors."""
    return 1 / (f + (1 - f) / P)

if __name__ == "__main__":
    print("sequential " + "".join(f"{P:>8}" for P in (8, 40, 2560)) + "   unlimited")
    for f in (0.001, 0.01, 0.05, 0.2):
        print(f"{f:10.1%} " + "".join(f"{speedup(f, P):8.1f}" for P in (8, 40, 2560)) + f"{1 / f:12.0f}")
```

```
$ uv run mine/amdahl.py
sequential        8      40    2560   unlimited
      0.1%      7.9    38.5   719.3        1000
      1.0%      7.5    28.8    96.3         100
      5.0%      5.9    13.6    19.9          20
     20.0%      3.3     4.5     5.0           5
```

<!-- figure: c09-amdahl | Amdahl's law: speedup against the number of processors, for four sequential fractions (both axes logarithmic). Each curve rises with the processors until it meets its ceiling of 1/f. -->

The 5% row is the one in the text: 13.6 times on 40 compute units, 19.9 on all
2,560 lanes, and never more than 20. With 0.1% sequential the lanes are still
worth having (719 times), and at 20% nothing past 8 processors matters: 3.3
times on 8, 5.0 on 2,560.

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

The law can be checked on reads whose times are random, which is closer to a
memory controller than the round 500 ns is. This program starts 3.125 reads of 64
bytes per nanosecond (200 GB/s), lets each take an exponentially distributed
time of 500 ns on average, and counts how many are under way at 10,000 moments.
It is a simulation, not a measurement. Save it as `python/mine/little.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
line, latency, wanted = 64, 500.0, 200.0     # bytes per read, mean ns until it returns, GB/s we want

rate = wanted / line                         # reads started per ns
start = np.cumsum(rng.exponential(1 / rate, 200_000))
end = start + rng.exponential(latency, start.size)   # every read takes a different time
probe = np.linspace(start[5000], start[-5000], 10_000)
in_flight = np.searchsorted(start, probe) - np.searchsorted(np.sort(end), probe)

def bandwidth(reads):
    """GB/s of a memory that has `reads` of them under way at once."""
    return min(wanted, reads * line / latency)

if __name__ == "__main__":
    seen = (start.size - 1) / (start[-1] - start[0])
    print(f"throughput {seen:.3f} reads/ns x latency {(end - start).mean():.0f} ns = {seen * (end - start).mean():.0f} reads in flight")
    print(f"counted at {len(probe):,} moments: {in_flight.mean():.0f} reads, {in_flight.mean() * line / 1e3:.0f} KB")
    print("reads in flight   GB/s")
    for reads in (1, 64, 1024, 1563, 8192):
        print(f"{reads:15,d} {bandwidth(reads):6.1f}")
```

```
$ uv run mine/little.py
throughput 3.129 reads/ns x latency 501 ns = 1567 reads in flight
counted at 10,000 moments: 1569 reads, 100 KB
reads in flight   GB/s
              1    0.1
             64    8.2
          1,024  131.1
          1,563  200.0
          8,192  200.0
```

<!-- figure: c09-little | Bandwidth that a memory with 500 ns latency delivers, against the 64-byte reads in flight (both axes logarithmic). It rises in proportion to the reads in flight until the 200 GB/s of the machine, which takes 1,563 of them. -->

Counting gives 1,569 reads in flight, and throughput times latency gives 1,567,
though no read took exactly 500 ns. That is the text's 100 KB, in 64-byte
reads. The table is what a memory delivers with fewer reads under way: one
thread alone gets 0.1 GB/s, and 200 GB/s takes 1,563 reads in flight.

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
