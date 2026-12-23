# 7. Measuring: what bounds a kernel, and how to benchmark honestly

**Read:** `python/bench/perceptron.py`.
**Run:** `cd python && uv run --group bench bench/perceptron.py` (about 10
minutes; the Lean rows each build a float64 CPU reference first).

## The roofline, in two numbers

A kernel is limited by its memory traffic or by its arithmetic, whichever
takes longer:

    time ≥ max(bytes moved / memory bandwidth,  FLOPs / peak FLOP rate)

**Arithmetic intensity** = FLOPs / bytes. The Radeon 8060S has about 256
GB/s of theoretical bandwidth (LPDDR5X-8000, 256-bit), of which kernels reach
around 200, and 14.8 TFLOP/s of float32 compute (29.7 with RDNA 3's dual
issue). Below roughly 60 to 120 FLOPs per byte,
a kernel is memory-bound.

The perceptron's step does 2 FLOPs per float of X per pass (a multiply and an
add) on 4 bytes, so 0.5 FLOP/byte: hopelessly memory-bound. Its time is the
number of passes over X × 512 MiB ÷ bandwidth. Nothing else matters until
that is fixed. Everything element-wise is on [B] vectors, 1,024 times smaller
than X.

LLM decoding is in the same regime: every weight is read once per token. So
is most of training's non-GEMM work (norms, activations, optimizers). GEMMs
are the main compute-bound exception (lesson 9).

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
  the way, which is how lesson 8 started.
- **Repeat.** Run it more than once; these numbers move by a few percent.

## Results

One step at 131072 × 1024 float32 (X = 512 MiB), Radeon 8060S, PyTorch 2.15
(ROCm 10.0 wheels from pytorch.org):

| engine | ms/step | X reads | GB/s of X |
|---|---|---|---|
| PyTorch eager | 6.66 | 2 | 161 |
| `torch.compile` | 5.17 | 2 | 208 |
| LeanGrad, unfused (Lean / Python) | 5.60 / 5.78 | 2 | 192 / 186 |
| LeanGrad, fused, direct Vulkan (Lean / Python) | **2.61** / 2.66 | 1 | 206 / 202 |
| LeanGrad, fused, Kompute (Lean / Python) | 2.59 / 2.71 | 1 | 207 / 198 |

Every engine's gradients matched PyTorch's to within 6e-9 to 3e-8 before
timing.

What to take from it:

- **Unfused, we sit between eager and compiled PyTorch.** Both read X twice,
  so the difference is kernel quality: about 193 GB/s for ours, 164 for
  eager, 210 for Inductor's generated kernels.
- **Fusion beats everything by changing the algorithm, not the kernels.**
  One pass over X at about 200 GB/s is twice as fast as two passes at a
  similar rate. No amount of tuning the two-pass version gets there.
- **Lean = Python, Vulkan ≈ Kompute** at this size: the GPU work dominates,
  and both languages drive the same C runtime and kernels. On the small
  problem the backends differ (lesson 4); here they don't.

## Exercises

1. Run the bench at `--features 256` and `--features 4096` (fusion needs
   ≤ 1,024 on this GPU; past that the planner falls back, and the bench
   still runs). Where does each engine's time go as rows get shorter?
2. Shrink the batch until overhead dominates (`--batch 1024`). Plot ms/step
   against bytes of X for each engine on log-log axes. The flat part is
   launch overhead, the sloped part is bandwidth.
3. Write the stream kernel from lesson 5's exercise and add its row to the
   table: the fastest anything can be.
