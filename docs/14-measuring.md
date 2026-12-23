# 14. Measuring

**Code:** `python/bench/perceptron.py`.
**Run:** `cd python && uv run --group bench bench/perceptron.py` (about 4
minutes; the Lean rows each build a float64 CPU reference first).

The rule for making programs fast is to **measure first**: find what limits
the program, and only then change it. Chapter 8 predicted what limits ours. This
chapter checks, and shows how easy it is to fool yourself on the way.

## Benchmarking hygiene

What `bench/perceptron.py` does, and why:

- **Correctness first.** Every engine's gradients are checked against PyTorch
  eager before it is timed. A fast wrong answer isn't a result.
- **The same work.** Every engine does forward, backward and an SGD update,
  and finishes each step before the next: ours read the gradients back,
  PyTorch synchronizes.
- **Warm-up.** Five untimed steps first. `torch.compile` compiles on the
  first call, drivers compile pipelines on first use, caches fill.
- **Report what sets the pace.** ms/step, and the bandwidth it implies for
  the traffic that should dominate (passes over X × 512 MiB / time). If a
  kernel's GB/s is far below the machine's, something other than memory is in
  the way, which is how chapter 15 started.
- **Repeat.** Run it more than once; these numbers move by a few percent.

## Build it: a small benchmark

When is it worth using the GPU at all? Save as `python/mine/speed.py`:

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

It times one perceptron step, three ways, for growing amounts of data. Our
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
work and waiting for it. From 65,536 rows on, that price disappears and
bandwidth takes over, and the GPU wins by 9 to 12 times. At 256 MiB the last
column nears the 200 GB/s that chapter 8 used. The fused plan (next chapter) is
about twice as fast as the unfused one there, as predicted from the bytes
alone.

Now a warning. We said "our second run" because we ran it three times. Most
cells agreed within 20%. But the 4,096-row unfused step took 0.169, 0.398 and
0.158 ms, and the fused one 1.000, 0.072 and 0.071 ms. These are already
medians of 50 repeats. Had we run it once, we might have published that fusion
makes that size six times slower, and explained it too. Between kernels this
short the GPU can change its clock speed, and whole runs land in one state or
another. So repeat the *program*, not only the loop, and be most suspicious of
the number you were about to build a story on.

## Against PyTorch

One step at 131072 × 1024 float32 (X = 512 MiB), Radeon 8060S, PyTorch 2.15
(ROCm 10.0 wheels from pytorch.org):

| engine | ms/step | X reads | GB/s of X |
|---|---|---|---|
| PyTorch eager | 6.66 | 2 | 161 |
| `torch.compile` | 5.17 | 2 | 208 |
| LeanGrad, unfused (Lean / Python) | 5.60 / 5.78 | 2 | 192 / 186 |
| LeanGrad, fused, direct Vulkan (Lean / Python) | **2.61** / 2.66 | 1 | 206 / 202 |
| LeanGrad, fused, Kompute (Lean / Python) | 2.59 / 2.71 | 1 | 207 / 198 |

Every engine's gradients matched PyTorch's to within 5e-9 to 3e-8 before
timing.

What to take from it:

- **Unfused, we sit between eager and compiled PyTorch.** Both read X twice,
  so the difference is kernel quality: about 190 GB/s for ours, 161 for
  eager, 208 for Inductor's generated kernels.
- **Fusion beats everything by changing the algorithm, not the kernels.**
  One pass over X at about 200 GB/s is twice as fast as two passes at a
  similar rate. No amount of tuning the two-pass version gets there.
- **Lean = Python, Vulkan ≈ Kompute** at this size: the GPU work dominates,
  and both languages drive the same C runtime and kernels. On the small
  problem the backends differ (chapter 11); here they don't.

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
