# 14. Measuring

**Code:** `python/bench/perceptron.py`.
**Run:** `cd python && uv run --group bench bench/perceptron.py` (about 4
minutes; the Lean rows each build a float64 CPU reference first).

The rule for making programs fast is to **measure first**: find out what limits
the program, and only then change it. Chapter 8 predicted what limits ours, and
this chapter checks. It also shows how many ways there are to fool yourself on
the way, one of which I very nearly fell for.

## Benchmarking hygiene

Here is what `bench/perceptron.py` does, and what would go wrong without each
habit:

- **Correctness first.** Every engine's gradients are checked against PyTorch
  eager before it is timed. A fast wrong answer isn't a result, however good it
  looks in a table.
- **The same work.** Every engine does forward, backward and an SGD update,
  and finishes each step before the next: ours read the gradients back,
  PyTorch synchronizes (`torch.cuda.synchronize()`, which waits for the GPU).
  A GPU works through its queue while the CPU runs on ahead, so a timer that
  doesn't wait for it only measures how fast work is handed out. And an engine
  that skips part of the step wins a race it wasn't running.
- **Warm-up.** Five untimed steps first. `torch.compile` compiles on the
  first call, drivers compile pipelines on first use, caches fill. Timed,
  those one-time costs would land on the first steps and make an engine look
  slower than it runs.
- **Report what sets the pace.** ms/step, and the bandwidth it implies for
  the traffic that should dominate (passes over X × 512 MiB / time). If a
  kernel's GB/s is far below the machine's, something other than memory is in
  the way, which is how chapter 15 started.
- **Repeat.** Run it more than once. These numbers move by a few percent, and
  a whole run can land in a slow state, as the next section shows.

## Build it: a small benchmark

When is it worth using the GPU at all? Save this as `python/mine/speed.py`:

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

It times one perceptron step three ways, for growing amounts of data. My
second run printed:

```
$ uv run mine/speed.py
   rows  MiB of X  cpu.run ms  unfused ms  fused ms  fused GB/s
     16      0.02       0.015       0.044     0.039         0.4
    256      0.25       0.025       0.087     0.043         6.0
   4096      4.00       0.080       0.398     0.072        58.6
  65536     64.00       3.852       0.737     0.410       163.7
 262144    256.00      17.839       2.877     1.437       186.8
```

Read it from the top. With 16 rows the GPU *loses* to numpy: the step costs
about 0.04 ms whatever it computes, because that is the price of submitting
work and waiting for it, and numpy has finished before the GPU has its coat
on. From 65,536 rows on, that fixed price is small next to the time spent
moving data, bandwidth takes over, and the GPU wins by 9 to 12 times. At
256 MiB the last column nears the 200 GB/s that chapter 8 used, and the fused
plan (next chapter) is about twice as fast as the unfused one, as the bytes
alone predicted.

Now a confession. I said "my second run" because I ran it three times. Most
cells agreed within 20%. But the 4,096-row unfused step took 0.169, 0.398 and
0.158 ms, and the fused one 1.000, 0.072 and 0.071 ms, and these are already
medians of 50 repeats. Had I run it once, I might have published that fusion
makes that size six times slower, and explained it too (explanations are never
in short supply). Between kernels this short the GPU can change its clock
speed, and whole runs land in one state or another. So repeat the *program*,
not only the loop, and be most suspicious of the number you were about to
build a story on.

## How to compare two versions

Timing noise has a shape. Nothing makes a kernel finish early, but plenty of
things can make it late: another program, a clock change, an interrupt. So the
times pile up near the true cost, with a long tail on the slow side, and that
shape decides which summary you should use. To see how much it matters, let's
invent such a kernel, compare it with *itself*, and count the false
discoveries. Save this as `python/mine/noisy.py`:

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
attempts, though there is none. More runs don't rescue the mean, at least not
at first; they make it *worse*, because with 25 runs it is nearly certain that
some of them were interrupted, and the mean faithfully averages the
interruptions in. The median ignores the tail as long as fewer than half the
runs are in it, and five runs are already decent.

The minimum looks best of all here, since the noise only ever adds. Use it to
ask what the kernel *can* do. But it hides anything that happens in most runs
and not in the best one, such as a clock that is usually lower, and neither
the minimum nor the median helps when the whole program lands in a slow state,
as mine did above. For that, repeat the program.

So before you believe that B is faster than A:

1. Compare A with A first. The difference you find is your noise, and anything
   smaller is nothing.
2. Alternate A, B, A, B instead of all A then all B, so that a slow drift hits
   both.
3. Report the spread along with the middle, so that whoever reads your numbers
   can see whether a difference is bigger than the noise.

And before you start optimizing at all, look at the shares. A kernel that takes
5% of the step can't give you more than 5%, however clever the rewrite (Amdahl's
law, chapter 9). So the first question to ask is "where does the time go?";
"what can I make faster?" comes later, tempting as it is.

## Against PyTorch

Finally, the comparison you have probably been waiting for. One step at
131,072 × 1,024 float32 (X = 512 MiB), Radeon 8060S, PyTorch 2.15 (ROCm 10.0
wheels from pytorch.org):

| engine | ms/step | X reads | GB/s of X |
|---|---|---|---|
| PyTorch eager | 6.66 | 2 | 161 |
| `torch.compile` | 5.17 | 2 | 208 |
| LeanGrad, unfused (Lean / Python) | 5.60 / 5.78 | 2 | 192 / 186 |
| LeanGrad, fused, direct Vulkan (Lean / Python) | **2.61** / 2.66 | 1 | 206 / 202 |
| LeanGrad, fused, Kompute (Lean / Python) | 2.59 / 2.71 | 1 | 207 / 198 |

Every engine's gradients matched PyTorch's to within 5e-9 to 3e-8 before
timing.

Unfused, my plan sits between eager and compiled PyTorch. Both of those read
X twice too, so the difference is kernel quality: about 190 GB/s for ours,
161 for eager, 208 for Inductor's generated kernels.

Fusion beats everything, and it gets there by changing the algorithm rather
than by polishing kernels: one pass over X at about 200 GB/s is twice as fast
as two passes at a similar rate, and no amount of tuning the two-pass version
gets there.

At this size Lean matches Python, and Vulkan nearly matches Kompute. The GPU
work dominates, and both languages drive the same C runtime and kernels. On
the small problem the backends differ (chapter 11); here they don't.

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
   launch overhead, the sloped part is bandwidth.
3. Write the stream kernel from chapter 12's exercise and add its row to the
   table: the fastest anything can be.
4. In `speed.py`, remove the warm-up and use the mean instead of the median.
   Which cells change most?

## Further reading

- Hoefler and Belli, "Scientific benchmarking of parallel computing systems", SC 2015. Twelve rules for reporting performance honestly. <https://doi.org/10.1145/2807591.2807644>
- Georges, Buytaert and Eeckhout, "Statistically rigorous Java performance evaluation", OOPSLA 2007. How often sloppy timing gives the wrong conclusion. <https://doi.org/10.1145/1297027.1297033>
- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", *Communications of the ACM* 52, 2009. The model of chapter 8. <https://doi.org/10.1145/1498765.1498785>
