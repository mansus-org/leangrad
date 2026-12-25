# 14. Measuring

**Code:** `python/bench/perceptron.py`.
**Run:** `cd python && uv run --group bench bench/perceptron.py` (about 4
minutes; the Lean rows each build a float64 CPU reference first).

The rule for making programs fast is to **measure first**: find out what limits
the program, and only then change it. Chapter 8 predicted, from bytes and
bandwidth alone, that one perceptron step at 131,072 × 1,024 is limited by
memory: reading X twice at 200 GB/s takes 5.4 ms, and doing the arithmetic at
peak speed takes 0.04 ms. This chapter checks that prediction, first with a
small benchmark you write yourself and then with the full one against PyTorch,
and it shows how many ways a timer can fool you.

## Benchmarking hygiene

These are the habits behind `bench/perceptron.py`, each with the wrong number
it keeps out of the table:

- Check correctness first. Every engine's gradients are checked against
  PyTorch eager before it is timed, because a fast wrong answer isn't a
  result, however good it looks in a table.
- Give every engine the same work. Each one does forward, backward and an SGD
  update, and finishes each step before starting the next: ours read the
  gradients back, and PyTorch synchronizes (`torch.cuda.synchronize()`, which
  waits for the GPU). The waiting matters because a GPU works through its
  queue while the CPU runs on ahead, so a timer that doesn't wait for it only
  measures how fast work is handed out. An engine that skipped part of the
  step would look faster for doing less.
- Warm up. Five untimed steps come first: `torch.compile` compiles on the
  first call, drivers compile pipelines on first use, and caches fill. If
  those one-time costs were timed, they would land on the first steps and make
  an engine look slower than it runs.
- Report what sets the pace: ms/step, and the bandwidth it implies for the
  traffic that should dominate (passes over X × 512 MiB / time). If a kernel's
  GB/s is far below the machine's, something other than memory is in the way,
  which is how chapter 15 started.
- Repeat: run the whole benchmark more than once. These numbers move by a few
  percent from run to run, and a whole run can land in a slow state, as the
  next section shows.

## Build it: a small benchmark

Below some amount of data the GPU isn't worth using at all. To find that amount
for the perceptron step, save this as `python/mine/speed.py`:

```python
import sys, time
import numpy as np
sys.path.insert(0, "examples")
from perceptron import perceptron
from leangrad import cpu, grad
from leangrad.gpu import vulkan
from leangrad.gpu.backend import Compiled

def median_ms(f, warmup=5, repeats=50):
    for _ in range(warmup):
        f()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return np.median(times) * 1e3

gpu = vulkan.Backend(0)
rng = np.random.default_rng(0)
n = 256
print(f"{'rows':>7} {'MiB of X':>9} {'cpu.run ms':>11} {'unfused ms':>11} {'fused ms':>9} {'fused GB/s':>11}")
for B in (16, 256, 4096, 65536, 262144):
    t, loss, params = perceptron(B, n)
    outputs = [loss, *grad(t, loss, params)]
    env = {"X": rng.uniform(-1, 1, (B, n)), "y": rng.uniform(0, 1, B), "w": rng.uniform(-1, 1, n), "b": np.zeros(())}
    row = [median_ms(lambda: cpu.run(t, env), 1, 5)]
    for fuse in (False, True):
        c = Compiled(gpu, t, outputs, fuse=fuse)
        c.write(env)
        row.append(median_ms(c.run))
    mib = B * n * 4 / 2**20
    print(f"{B:7} {mib:9.2f} {row[0]:11.3f} {row[1]:11.3f} {row[2]:9.3f} {mib * 2**20 / row[2] / 1e6:11.1f}")
```

It times one perceptron step with 256 features three ways: on the CPU with
`cpu.run`, chapter 6's float64 reference, which runs on numpy; and on the GPU
with the unfused and the fused plan. It does so at five sizes, from 16 rows to
262,144. My second run printed:

```
$ uv run mine/speed.py
   rows  MiB of X  cpu.run ms  unfused ms  fused ms  fused GB/s
     16      0.02       0.015       0.044     0.039         0.4
    256      0.25       0.025       0.087     0.043         6.0
   4096      4.00       0.080       0.398     0.072        58.6
  65536     64.00       3.852       0.737     0.410       163.7
 262144    256.00      17.839       2.877     1.437       186.8
```

Read it from the top. With 16 rows the GPU *loses* to numpy. A GPU step costs
about 0.04 ms whatever it computes, because that is the price of submitting
work and waiting for it, while numpy does the step at that size in 0.015 ms.
From 65,536 rows on, that fixed price is small next to the time spent moving
data, bandwidth takes over, and the GPU wins by 9 to 12 times. At 256 MiB the
last column nears the 200 GB/s that chapter 8 used, and the fused plan (next
chapter) takes 1.437 ms to the unfused plan's 2.877. That factor of about two
is what the bytes alone predict, since the fused plan reads X once and the
unfused one reads it twice.

That was the second of three runs, and the three didn't all agree. Most cells
matched within 20%, but the 4,096-row unfused step took 0.169, 0.398 and
0.158 ms, and the fused one 1.000, 0.072 and 0.071 ms, and these are already
medians of 50 repeats. Had I run the program once, I might have published that
fusion makes that size six times slower, and written an explanation to go with
it. Between kernels this short the GPU can change its clock speed, and whole
runs land in one state or another. So repeat the *program*, not only the loop
inside it, and be most suspicious of the number you were about to build a story
on (here it would have been that 1.000 ms).

## Comparing two versions

Timing noise has a shape. Nothing makes a kernel finish early, but plenty of
things can make it late (another program, a clock change, an interrupt), and
so the times pile up near the true cost with a long tail on the slow side. That
shape decides which summary you should use. The program below invents such a
kernel and compares it with *itself*: for 1, 5, 25 and 100 runs per version,
2,000 times each, it counts how often two identical versions seem to differ by
more than 5%. Save it as `python/mine/noisy.py`:

```python
import numpy as np

rng = np.random.default_rng(0)

def times(n):
    """n timings of a 2 ms kernel: a little jitter, and now and then an interruption."""
    return 2.0 + rng.exponential(0.05, n) + np.where(rng.random(n) < 0.1, rng.exponential(2.0, n), 0)

# "Is version B faster than A?" They are the same program, so any difference is noise.
print("how often two identical versions seem to differ by more than 5%")
print("runs     mean   median      min")
for n in (1, 5, 25, 100):
    wrong = {"mean": 0, "median": 0, "min": 0}
    for _ in range(2000):
        a, b = times(n), times(n)
        for name in wrong:
            f = getattr(np, name)
            wrong[name] += abs(f(a) / f(b) - 1) > 0.05
    print(f"{n:4}  " + " ".join(f"{w / 2000:8.1%}" for w in wrong.values()))
```

```
$ uv run mine/noisy.py
how often two identical versions seem to differ by more than 5%
runs     mean   median      min
   1     29.9%    29.9%    29.9%
   5     52.2%     5.5%     0.1%
  25     60.5%     0.0%     0.0%
 100     33.6%     0.0%     0.0%
```

With one run each, you "find" a difference of more than 5% in 30% of the
attempts, though there is none. With more runs the mean gets *worse*, at least
at first: it shows a false difference 52.2% of the time with 5 runs and 60.5%
with 25, because with 25 runs it is nearly certain that some of them were
interrupted, and the mean averages those interruptions in with the rest. The
median, which is what `speed.py` reports, ignores the tail as long as fewer
than half the runs are in it, and five runs already bring its false
discoveries down to 5.5%.

The minimum looks best of all here, since the noise only ever adds. Use it to
ask what the kernel *can* do. But it hides anything that happens in most runs
and not in the best one, such as a clock that is usually lower. And neither the
minimum nor the median can help when the whole program lands in a slow state,
as mine did above, because then every repeat inside that run is slow too.

Before you believe that B is faster than A:

1. Compare A with A first. The difference you find is your noise, and a
   difference between A and B smaller than that tells you nothing.
2. Alternate A, B, A, B instead of all A then all B, so that a slow drift hits
   both.
3. Report the spread along with the middle, so that whoever reads your numbers
   can see whether a difference is bigger than the noise.

The second rule can be tried on a kernel that cannot differ from itself. This
program times two identical kernels while the clock slows by 20% over the whole
experiment, once with all of A's runs before B's and once alternating, and counts
how often the medians seem to differ by more than 5%. Save it as
`python/mine/drift.py`:

```python
import numpy as np

rng = np.random.default_rng(0)

def timings(n, alternate):
    """Times of two identical kernels, A and B, while the clock slows by 20% over the whole experiment."""
    k = np.arange(2 * n)
    t = 2.0 * (1 + 0.2 * k / (2 * n)) + rng.exponential(0.05, 2 * n)
    first = k % 2 == 0 if alternate else k < n      # which runs are A's
    return t[first], t[~first]

if __name__ == "__main__":
    print("how often two identical versions seem to differ by more than 5%, by the median")
    print("runs   all A, then all B   A, B, A, B")
    for n in (5, 25, 100):
        wrong = []
        for alternate in (False, True):
            ab = [timings(n, alternate) for _ in range(2000)]
            wrong.append(np.mean([abs(np.median(a) / np.median(b) - 1) > 0.05 for a, b in ab]))
        print(f"{n:4} {wrong[0]:19.1%} {wrong[1]:12.1%}")
```

```
$ uv run mine/drift.py
how often two identical versions seem to differ by more than 5%, by the median
runs   all A, then all B   A, B, A, B
   5               98.0%         9.8%
  25              100.0%         0.0%
 100              100.0%         0.0%
```

<!-- figure: c14-drift | Fifty timings of two identical kernels while the clock slows, with A hollow and B solid. All A then all B: B ran later, so it looks 10% slower. Alternating: the drift hits both alike. -->

Run in blocks, identical kernels differ by more than 5% in 98% of the experiments
with 5 runs and in every one with more. Alternating, they do so in 9.8% with 5
runs (that is the noise of the median, as in `noisy.py`) and never with more.

All of this assumes you already know which kernel is worth a second version.
Before you start optimizing at all, find out where the time goes: a kernel
that takes 5% of the step can't give you more than 5%, however clever the
rewrite (Amdahl's law, chapter 9).

## Against PyTorch

`bench/perceptron.py` times the full-size step: 131,072 × 1,024 float32
(X = 512 MiB) on the Radeon 8060S, against PyTorch 2.15 (ROCm 10.0 wheels from
pytorch.org):

| engine | ms/step | X reads | GB/s of X |
|---|---|---|---|
| PyTorch eager | 6.66 | 2 | 161 |
| `torch.compile` | 5.17 | 2 | 208 |
| LeanGrad, unfused (Lean / Python) | 5.60 / 5.78 | 2 | 192 / 186 |
| LeanGrad, fused, direct Vulkan (Lean / Python) | **2.61** / 2.66 | 1 | 206 / 202 |
| LeanGrad, fused, Kompute (Lean / Python) | 2.59 / 2.71 | 1 | 207 / 198 |

Every engine's gradients matched PyTorch's to within 5e-9 to 3e-8 before
timing.

Unfused, my plan sits between eager and compiled PyTorch. All three read X
twice, so the difference is kernel quality: about 190 GB/s for ours, 161 for
eager and 208 for the kernels Inductor generates for `torch.compile`. The
unfused Lean step takes 5.60 ms, within 4% of the 5.4 ms that chapter 8
predicted for two reads of X.

The fused rows beat everything else in the table, and they get there by
changing the algorithm: one pass over X at about 200 GB/s is twice as fast as
two passes at a similar rate. The row I'd point to is `torch.compile`'s. It
runs its two passes at 208 GB/s, a higher rate than any LeanGrad row reaches,
and still takes 5.17 ms to the fused plan's 2.61; no amount of tuning the
two-pass version gets there.

At this size Lean matches Python, and Vulkan nearly matches Kompute, because
the GPU work dominates and both languages drive the same C runtime and
kernels. On the small problem the backends differ (chapter 11); at 512 MiB
they don't.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-14).

- **P1.** Five runs take 2.1, 2.0, 2.2, 2.1 and 9.6 ms. Compute the mean and the
  median. Which one describes the kernel?
- **P2.** A kernel takes 80% of a step. You make it 4 times as fast. How much
  faster is the step?
- **I1.** Replace 9.6 by 96 in P1. Predict what happens to the mean and the
  median, then check with the `statistics` module.

## Exercises

1. Run the bench at `--features 256` and `--features 4096` (fusion needs
   ≤ 1,024 on this GPU; past that the planner falls back, and the bench
   still runs). Where does each engine's time go as rows get shorter?
2. Shrink the batch until overhead dominates (`--batch 1024`). Plot ms/step
   against bytes of X for each engine on log-log axes. The flat part is
   launch overhead and the sloped part is bandwidth.
3. Write the stream kernel from chapter 12's exercise and add its row to the
   table, which then shows the fastest anything can be.
4. In `speed.py`, remove the warm-up and use the mean instead of the median.
   Which cells change most?

## Further reading

- Hoefler and Belli, "Scientific benchmarking of parallel computing systems", SC 2015. Twelve rules for reporting performance honestly. <https://doi.org/10.1145/2807591.2807644>
- Georges, Buytaert and Eeckhout, "Statistically rigorous Java performance evaluation", OOPSLA 2007. How often sloppy timing gives the wrong conclusion. <https://doi.org/10.1145/1297027.1297033>
- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", *Communications of the ACM* 52, 2009. The model of chapter 8. <https://doi.org/10.1145/1498765.1498785>
