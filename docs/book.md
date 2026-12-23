# The LeanGrad Book

### Machine learning and GPU computing, from first principles

This book explains everything in this repository, assuming only that you can
program. No calculus beyond "slope of a line", no GPU experience, no Lean. Read
it alongside [the course](README.md): the course says *what to run and what to
change*; the book says *why any of it works*. Each chapter names the code it
explains, so you can keep a file open next to it.

**How this book was checked.** Every claim was checked twice, in December
2026. Claims about the code were checked in the code and by running it, and
measured numbers against the raw output of their runs (medians where runs
vary). Facts about hardware, models and tools were checked against the
vendor's or project's documentation and a second source, such as the GPU
driver or a model's configuration file. Statements from the literature were
checked against the original papers, each one resolved through arXiv or
Crossref. Each chapter ends with further reading. The full record is in
[How this book was checked](verification.md).

**Contents**

- Part I: Learning is optimization
  1. [Models, data and loss](#1-models-data-and-loss)
  2. [Derivatives and gradient descent](#2-derivatives-and-gradient-descent)
  3. [The chain rule, run backwards: automatic differentiation](#3-the-chain-rule-run-backwards-automatic-differentiation)
  4. [Trusting numbers: floating point and checking](#4-trusting-numbers-floating-point-and-checking)
- Part II: Computers that do many things at once
  5. [Why GPUs](#5-why-gpus)
  6. [How a GPU runs your code](#6-how-a-gpu-runs-your-code)
  7. [Talking to a GPU: Vulkan](#7-talking-to-a-gpu-vulkan)
  8. [Parallel patterns](#8-parallel-patterns)
  9. [From a tape to GPU work](#9-from-a-tape-to-gpu-work)
  10. [Making it fast](#10-making-it-fast)
- Part III: Language models
  11. [Text as numbers](#11-text-as-numbers)
  12. [The transformer](#12-the-transformer)
  13. [Training at scale](#13-training-at-scale)
  14. [Generating text](#14-generating-text)
  15. [Teaching a model: fine-tuning, distillation, reinforcement learning](#15-teaching-a-model-fine-tuning-distillation-reinforcement-learning)
- Part IV: The tools around the work
  16. [Lean, for this repository](#16-lean-for-this-repository)
  17. [Reproducible environments: Nix and uv](#17-reproducible-environments-nix-and-uv)
  18. [How the repository fits together](#18-how-the-repository-fits-together)
- [Glossary](#glossary)

---

# Part I: Learning is optimization

## 1. Models, data and loss

A **model** is a function with adjustable numbers inside it. Those numbers are
its **parameters** (or *weights*). The perceptron of `Examples/Perceptron.lean`
is about the smallest useful one:

    prediction = σ(x · w + b)

- `x` is one example's **features**: a list of n numbers describing it.
- `w` (n numbers) and `b` (one number) are the parameters.
- `x · w = x₁w₁ + x₂w₂ + … + xₙwₙ` is the **dot product**: a weighted sum,
  where each weight says how much its feature matters.
- `σ(z) = 1 / (1 + e^(−z))` is the **sigmoid**, which squashes any number into
  (0, 1), so the prediction reads like a probability.

<!-- figure: neuron | The perceptron. Each feature is multiplied by its weight, the products are added up together with b, and the sigmoid squashes the sum into a prediction between 0 and 1. -->

**Data** is a pile of examples with known answers: inputs `x` and targets `y`.
Stacking B examples as rows gives a matrix X with B rows and n columns, and the
predictions for all of them at once are `σ(X·w + b)`, one per row.

A **loss** is one number that says how wrong the model is on the data. The
perceptron uses the mean squared error:

    L(w, b) = mean over examples of (prediction − target)²

It is 0 when every prediction is exact and grows with every mistake. **Training**
(or **learning**) means changing w and b to make L small. That is the whole
idea. Everything in machine learning is a variation on "pick a model, pick a
loss, make the loss small", including language models, which only differ in
the function (much bigger) and the loss (lesson 10).

The example generates its data from a hidden "teacher" perceptron with known
weights, so we know a perfect answer exists, and can check that training finds
it: the learned `b` comes out at 0.4988 where the teacher used 0.5.

### Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, chapter 5, "Machine Learning Basics". <https://www.deeplearningbook.org/contents/ml.html>
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning*, the chapter "Linear Regression", with code. <https://d2l.ai/chapter_linear-regression/index.html>
- Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 1958. The original perceptron. <https://doi.org/10.1037/h0042519>


## 2. Derivatives and gradient descent

How do you make L smaller when you can't see the shape of the function?
Locally, by feel: try to find which direction is "downhill" and take a small
step that way.

The **derivative** of a function at a point is its slope there: how much the
output changes per unit change of the input, for very small changes. For
f(w) = w², the slope at w = 3 is 6: nudging w from 3 to 3.001 changes f by
about 0.006.

With many parameters, each has its own slope: the **partial derivative**
∂L/∂wᵢ is how L changes when only wᵢ moves. Together, the partial derivatives
of all parameters form the **gradient**, written ∇L or ∂L/∂w. It has the same
shape as the parameters, and it points in the direction in which L *increases*
fastest. So stepping against it decreases L fastest:

    w ← w − lr · ∂L/∂w            (gradient descent)

`lr`, the **learning rate**, is the step size. Too small and training crawls;
too large and each step overshoots the valley and L goes up instead (change
`lr` in `Examples/Perceptron.lean` to 40 and watch the loss). The perceptron
uses lr = 4; the language model of lesson 10 uses Adam (chapter 13) with
3·10⁻³.

<!-- figure: descent | Gradient descent on L(w) = (w − 3)² + 1, starting from w = 0 with learning rate 0.3. Each step moves against the slope, so the steps shrink as the curve flattens near the minimum. The values are computed, not sketched. -->

Why does it work? Near a point, any smooth function looks like a straight
line (that's what having a derivative means): L(w + δ) ≈ L(w) + ∇L · δ. With
δ = −lr·∇L, the change is −lr·|∇L|², negative for small lr. Repeat until the
gradient is (nearly) zero: a minimum, or at least a flat spot.

### Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 4, "Numerical Computation", which covers gradient-based optimization. <https://www.deeplearningbook.org/contents/numerical.html>
- Ruder, "An overview of gradient descent optimization algorithms", 2016: from plain gradient descent to Adam. <https://arxiv.org/abs/1609.04747>


## 3. The chain rule, run backwards: automatic differentiation

Writing derivatives by hand for every model would be miserable. Instead, the
program computes them, exactly, from the code that computes the loss. That is
**automatic differentiation**, and its key ingredient is the **chain rule**:
the derivative of a composition is the product of the derivatives of the
parts. If z = w·x and L = z², then

    ∂L/∂w = ∂L/∂z · ∂z/∂w = 2z · x

### Recording the computation: the tape

To apply the chain rule, the program needs the computation as data, a list of
steps it can walk over. LeanGrad records a **tape** (`LeanGrad/Tape.lean`):

    %0 = input X : [256, 16]
    %2 = param w : [16]
    %4 = matvec %0 %2 : [256]      z0 = X·w
    %5 = expand %3 : [256]         b, repeated for each row
    %6 = add %4 %5 : [256]         z = X·w + b
    %7 = sigmoid %6 : [256]
    %8 = sub %7 %1 : [256]         d = σ(z) − y
    %9 = mul %8 %8 : [256]
    %10 = sum %9 : []
    %11 = scale 0.003906 %10 : []  L = mean(d²)

Each node is one operation on whole **tensors** (arrays with a shape:
`[256, 16]` is a 256 × 16 matrix, `[]` a single number). Each names its inputs
by position (`%4` is node 4). Because a node can only use earlier nodes, the
list is automatically in a valid evaluation order. This format has many names:
tape, Wengert list, SSA (static single assignment), jaxpr in JAX, FX graph in
PyTorch's compiler.

### Walking backwards

**Forward mode** would push derivatives from inputs to output, once per
input: hopeless with thousands of parameters. **Reverse mode** goes the other
way: start from the loss, whose derivative with respect to itself is 1, and
walk the tape backwards. For each node, given g = ∂L/∂(its output), compute
how much each of its inputs contributed. That is a **vector-Jacobian product**
(VJP), and for each op it's a small formula (`vjp` in
`LeanGrad/Autodiff.lean`):

| op | output | gradient flowing to the inputs |
|---|---|---|
| add | a + b | a gets g, b gets g |
| mul | a ⊙ b | a gets g ⊙ b, b gets g ⊙ a |
| sigmoid | s = σ(a) | a gets g ⊙ s ⊙ (1 − s) |
| matvec | A·x | x gets Aᵀ·g, A gets g ⊗ x |
| sum | Σ a | every entry of a gets g |

(⊙ is entry-by-entry multiplication; Aᵀ is A transposed, rows swapped with
columns; ⊗ is the outer product, a matrix of all products uᵢvⱼ.)

One pass, in reverse, gives the gradient of *every* parameter at a cost of
a small constant times one forward pass, whatever the number of parameters
(at most about 5 in theory, by the Baur-Strassen theorem; about 3 in
practice, since a backward pass costs about two forward passes). That is
why every neural network is trained with reverse mode, which is also called
**backpropagation**.

Two details matter:

- **Accumulation.** If a value is used twice (`%9 = mul %8 %8` uses d twice),
  its gradient is the *sum* of the contributions from both uses. That's the
  multivariate chain rule, and forgetting it is a classic bug.
- **Pruning.** Only nodes that lead back to a parameter need a gradient. The
  data X doesn't, so its gradient (as big as X itself, 512 MiB) is never built.

### The backward pass is more tape

LeanGrad's `grad` doesn't compute numbers. It *appends nodes* to the tape that
will compute the gradient when the tape runs. The backward pass is just more
tape, so everything that runs tapes (CPU, GPU, the fusion pass of chapter 10)
handles it for free. JAX works the same way; PyTorch's eager mode instead
builds the graph as code runs and executes the backward functions directly.

<!-- figure: tape | The perceptron's real tape. Top: the forward nodes the example records. Bottom: the nodes grad appends, read from right to left, starting from ∂L/∂L = 1. d is used twice, so its two contributions are added; X and y get no gradient at all. -->

### Further reading

- Baydin, Pearlmutter, Radul and Siskind, "Automatic differentiation in machine learning: a survey", *JMLR* 18, 2018. The best single overview. <https://arxiv.org/abs/1502.05767>
- Griewank and Walther, *Evaluating Derivatives*, 2nd edition, SIAM, 2008. The reference text on automatic differentiation. <https://doi.org/10.1137/1.9780898717761>
- Wengert, "A simple automatic derivative evaluation program", *Communications of the ACM* 7(8), 1964. The tape, sixty years ago. <https://doi.org/10.1145/355586.364791>
- Baur and Strassen, "The complexity of partial derivatives", *Theoretical Computer Science* 22(3), 1983. The proof that all partial derivatives cost a constant factor more than the function. <https://doi.org/10.1016/0304-3975(83)90110-X>
- Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323, 1986. <https://doi.org/10.1038/323533a0>
- Karpathy, micrograd: reverse mode on scalars in about a hundred lines. <https://github.com/karpathy/micrograd>
- JAX documentation, "Understanding jaxprs" and "Autodidax: JAX core from scratch". <https://docs.jax.dev/en/latest/jaxpr.html>, <https://docs.jax.dev/en/latest/autodidax.html>
- PyTorch documentation, "Autograd mechanics" (define-by-run) and torch.fx (graphs for the compiler). <https://docs.pytorch.org/docs/stable/notes/autograd.html>, <https://docs.pytorch.org/docs/stable/fx.html>


## 4. Trusting numbers: floating point and checking

Computers store real numbers as **floating point**: a sign, a few digits (the
*mantissa*) and an exponent, like 6.02 × 10²³ but in binary. `float32` keeps
about 7 decimal digits and `float64` about 16. Every operation rounds, which
has odd consequences:

- (a + b) + c and a + (b + c) can differ in the last digits. Addition isn't
  associative, so any change in the order of a sum (more threads, a different
  kernel) changes results slightly. "Correct" means "within a tolerance", never
  "bit-identical", unless you fix the order (our GPU sums do).
- Subtracting nearly equal numbers loses digits ("cancellation").
- exp(90) overflows float32. Softmax and cross-entropy subtract a row's
  maximum before exponentiating for this reason (chapters 11 and 12).

<!-- figure: floats | Three floating-point formats, drawn to scale. The exponent sets the range; the mantissa sets how many digits survive. bf16 (chapter 13) keeps float32's range and gives up digits. -->

So how do we know `grad` is right? Two ways, both in this repository:

1. **A reference interpreter** (`LeanGrad/Cpu.lean`, `leangrad/cpu.py`) runs a
   tape in float64, one node at a time, as plainly as possible. Every fast path
   (GPU, fused, transformer) is compared against it.
2. **Central differences** (`LeanGrad/GradCheck.lean`): nudge one parameter
   entry by ±h and see how the loss moves:
   ∂L/∂x ≈ (L(x + h) − L(x − h)) / 2h. With h = 10⁻⁵ this agrees with the
   true derivative to between about 10⁻¹² and 10⁻¹⁰ (the perceptron:
   6·10⁻¹²; the whole tiny transformer: 8·10⁻¹¹), which is enough to catch
   any wrong VJP.
   `lake exe check` and `uv run --group test pytest` do it for every op.

Errors are reported as `max |a − b| / max(1, |a|, |b|)`: relative error for
big numbers and absolute error for small ones, so values near zero don't
produce huge ratios.

### Further reading

- Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1), 1991. <https://doi.org/10.1145/103162.103163>
- IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic*. <https://doi.org/10.1109/IEEESTD.2019.8766229>
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002. Chapter 4 is about the error of summation. <https://doi.org/10.1137/1.9780898718027>
- The Floating-Point Guide, a short practical introduction. <https://floating-point-gui.de/>


---

# Part II: Computers that do many things at once

## 5. Why GPUs

A CPU core runs one stream of instructions very fast, with big caches and
clever prediction so that each instruction waits as little as possible.
That's ideal for branchy, sequential code. A **GPU** makes the opposite trade.
It has thousands of simple lanes that run the same instruction on different
data, and it hides the wait for memory by switching to other work instead of
predicting. That's ideal for "the same arithmetic on millions of numbers",
which is exactly what model training is.

Two numbers describe any machine for this kind of work:

- **Memory bandwidth**: how many bytes per second can move between memory and
  the processor. The Radeon 8060S in this machine shares 256-bit LPDDR5X-8000
  memory with the CPU: 256 GB/s on paper, about 200 GB/s in practice.
- **Peak compute**: how many floating-point operations per second (FLOP/s).
  The 8060S has 40 compute units (2,560 lanes) at up to 2.9 GHz: 14.8
  TFLOP/s (10¹² FLOP/s) in float32, counting a fused multiply-add as two
  operations, or 29.7 on paper when RDNA 3's dual issue pairs every
  instruction. 16-bit matrix instructions go further (chapter 10).

Their ratio decides everything. A kernel that does few operations per byte
it reads is **memory-bound**: it finishes when the bytes have moved, and
faster arithmetic wouldn't help. One that does many is **compute-bound**. The
crossover here is between about 60 and 120 FLOP per byte. Chapter 10's two case studies are
one of each: the perceptron (0.5 FLOP/byte, memory-bound) and the matrix
product (up to hundreds of FLOP/byte, compute-bound). This picture, time ≥
max(bytes / bandwidth, FLOPs / peak), is called the **roofline**.

<!-- figure: roofline | The roofline of this machine with five measured kernels (log scales). Kernels near the diagonal are limited by memory bandwidth. Fusing the perceptron step halved its bytes, which moved it right and up. The matrix products sit far from the diagonal: their limit is arithmetic, and how well the kernel organizes it. PyTorch's bfloat16 product uses the matrix cores, a higher ceiling than our float32 kernel can reach (16-bit numbers also halve the bytes, so its point sits further right). -->

### Further reading

- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", *Communications of the ACM* 52(4), 2009. <https://doi.org/10.1145/1498765.1498785>
- AMD, Ryzen AI Max+ 395 specifications: Radeon 8060S, 40 graphics cores at 2,900 MHz, 256-bit LPDDR5x-8000. <https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html>
- AMD ROCm documentation, "System Speed-of-Light" (RDNA): floating-point operations per compute unit per cycle, with and without dual issue. <https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/rdna/system-speed-of-light.html>
- Chips and Cheese, "Strix Halo's Memory Subsystem: Tackling iGPU Challenges", 2025. <https://old.chipsandcheese.com/2025/10/31/37437/>


## 6. How a GPU runs your code

You write one function, the **kernel**, and launch it over a grid of
**threads** (also called *invocations*). Each thread runs the same code and
uses its index to pick its piece of work, like a loop body where the loop
runs in parallel:

    // elementwise.comp: thread i computes entry i
    uint i = gl_GlobalInvocationID.x;
    if (i < n) o[i] = a[i] + b[i];

Threads are grouped:

- A **workgroup** is a block of threads (64 or 256 here) that runs on one
  **compute unit** (CU). Its threads can share fast on-chip memory (`shared`
  in GLSL; AMD calls it LDS) and wait for each other with `barrier()`.
  Different workgroups can't synchronize within one launch.
- Inside a workgroup, the hardware runs threads in **subgroups** that execute
  in lockstep: AMD calls them *waves* (64 lanes on this GPU), NVIDIA *warps*
  (32). Lanes of a subgroup can exchange values directly (`subgroupAdd` sums a
  value across all 64 lanes in a few instructions, no memory involved). If
  lanes of a subgroup take different branches of an `if`, both branches run
  with some lanes masked off: **divergence**, which costs time.

Memory comes in levels, from fastest and smallest to slowest and biggest:

| level | where | size | used for |
|---|---|---|---|
| registers | per thread | a few hundred floats at most | a thread's local variables |
| shared memory (LDS) | per workgroup | 64 KB | data a workgroup works on together |
| caches (L0, L1, L2, Infinity Cache) | automatic | KB to tens of MB | recently used data |
| DRAM | the system's RAM | GBs | everything else |

<!-- figure: gpu | Left: how threads are grouped, from 64-lane subgroups to workgroups on one of the 40 compute units. Right: the memory levels, fastest and smallest at the top. -->

Three rules follow:

1. **Coalescing.** When neighbouring threads read neighbouring addresses, the
   hardware merges their reads into a few wide transactions. Every kernel here
   arranges its loops so that consecutive threads touch consecutive floats.
2. **Latency hiding.** A read that misses the caches takes hundreds of clock cycles.
   A CU keeps many subgroups resident and switches to another one while a
   subgroup waits. The number of resident subgroups is the **occupancy**, and
   it is limited by how many registers and how much shared memory each one
   needs. Chapter 10 shows a kernel that slowed down by about 20% when launched
   with more subgroups than fit at once.
3. **Reuse.** Data loaded into registers or shared memory should be used as
   many times as possible before being thrown away. This is the whole idea of
   the tiled matrix product (chapter 10).

### Further reading

- AMD GPUOpen, Guthmann, "Occupancy explained", 2023: waves, latency hiding, and what limits occupancy, on AMD hardware. <https://gpuopen.com/learn/occupancy-explained/>
- Chips and Cheese, "Microbenchmarking AMD's RDNA 3 Graphics Architecture", 2023: caches, latency and dual issue, measured. <https://old.chipsandcheese.com/2023/01/07/microbenchmarking-amds-rdna-3-graphics-architecture/>
- Khronos, GL_KHR_shader_subgroup: subgroups and `subgroupAdd` in GLSL. <https://github.com/KhronosGroup/GLSL/blob/main/extensions/khr/GL_KHR_shader_subgroup.txt>
- NVIDIA, *CUDA Programming Guide*: the same execution model in NVIDIA's terms. <https://docs.nvidia.com/cuda/cuda-programming-guide/>
- AMD GPUOpen, "AMD GPU architecture programming documentation": the instruction-set manuals. <https://gpuopen.com/amd-gpu-architecture-programming-documentation/>
- Kirk, Hwu and El Hajj, *Programming Massively Parallel Processors*, 4th edition, Morgan Kaufmann, 2022. A textbook on GPU programming.


## 7. Talking to a GPU: Vulkan

The CPU can't call a kernel like a function. It **records** work into a
**command buffer** (launch this kernel on these buffers; then wait; then
launch that one), **submits** the buffer to a **queue**, and waits on a
**fence**, a flag the GPU raises when it is done. **Vulkan** is the
vendor-neutral standard API for this; CUDA (NVIDIA) and HIP (AMD) are
vendor-specific ones with more conveniences. `gpu/tape_vk.c` is a complete
runtime in about 550 lines, in six steps:

1. **Devices.** An *instance* (the Vulkan library), a *physical device* (a
   GPU, as the driver describes it), a *logical device* (our session with it),
   and a *queue* that accepts compute work.
2. **Buffers.** A buffer is a GPU array. Memory comes in *types* with
   properties: `DEVICE_LOCAL` (fast for the GPU), `HOST_VISIBLE` (the CPU can
   map it into its address space), `HOST_COHERENT` (no explicit flushes). On
   an integrated GPU like this one, a single type has all three, so the CPU
   writes inputs straight into the buffers kernels read and reads results the
   same way: **zero-copy**. A discrete GPU needs a staging copy across PCIe.
3. **Layouts.** Every kernel here shares one signature: up to 8 buffers at
   numbered *bindings*, plus 16 bytes of **push constants** (small arguments
   stored in the command buffer).
4. **Pipelines.** A kernel compiled for this GPU. Kernels are written in GLSL
   and compiled ahead of time to **SPIR-V**, a portable bytecode
   (`glslc`, driven by `lakefile.lean`). The driver compiles SPIR-V to machine
   code when the pipeline is created. **Specialization constants** are values
   fixed at that moment, so the driver can optimize for them (chapter 10).
5. **Dispatch.** Record "run kernel K with these buffers and push constants,
   on G workgroups". GPUs overlap consecutive kernels unless told not to, so
   when one kernel reads what an earlier one wrote, a **barrier** must sit
   between them. Barriers also stop useful overlap, so the runtime inserts one
   only where a dispatch touches a buffer written since the last barrier.
6. **Run.** Submit, wait on the fence. The recording is made once and replayed
   at every training step, so per-step CPU work is one submit and one wait.
   This is the same idea as CUDA Graphs.

<!-- figure: vulkan | The life of the Vulkan runtime. Devices, buffers and pipelines are set up once; the command buffer is recorded once; every training step writes inputs, replays it, and reads results. -->

The repository also runs everything through **Kompute**, a C++ library that
wraps Vulkan (`gpu/lean_kompute.cpp`), to show what an abstraction costs:
staging copies and a barrier after every dispatch. On the perceptron's small
default problem it is 1.6 times slower than the direct runtime (0.064
against 0.041 ms per step); on the 512 MiB problem the two are equal.

### Further reading

- Khronos, the Vulkan specification. <https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html>
- Khronos, *Vulkan Guide*, "Synchronization": barriers, and why they are needed. <https://docs.vulkan.org/guide/latest/synchronization.html>
- Khronos, the SPIR-V registry. <https://registry.khronos.org/SPIR-V/>
- Google, shaderc, which provides `glslc`. <https://github.com/google/shaderc>
- NVIDIA, "CUDA Graphs": record once, replay many times. <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>
- Kompute, the Vulkan wrapper compared here. <https://github.com/KomputeProject/kompute>


## 8. Parallel patterns

Almost every kernel is one of a handful of patterns (`gpu/kernels/`):

- **Map** (element-wise): one thread per output entry. `add`, `mul`,
  `sigmoid`, `silu`. Trivially parallel, memory-bound.
- **Reduce** (sum, max): combine many values into one. Within a workgroup,
  threads first reduce their own slice, then combine pairwise in log₂(threads)
  rounds through shared memory (`sum.comp`, `rows.glsl`), or across a
  subgroup with `subgroupAdd` (`matvec.comp`).
- **Two-pass reduce.** To reduce across workgroups, which can't synchronize,
  each writes a partial result, and a second kernel adds the partials
  (`mattvec_partial.comp` then `segsum.comp`). Float **atomics**
  (`atomicAdd`) would do it in one pass, but in whatever order threads arrive,
  so results would change from run to run. We keep a fixed order.
- **Row-wise**: one workgroup per row of a matrix, for ops that need a whole
  row (softmax needs the row's max and sum; RMSNorm its mean square)
  (`softmax.comp`, `rmsnorm.comp`, `cross_entropy.comp`).
- **Gather / scatter**: read or write at computed indices. An embedding lookup
  gathers table rows by token id (`embed.comp`); its gradient scatters rows
  back, adding where several tokens hit the same row.
- **Tiled matrix product**: chapter 10.

<!-- figure: reduce | A tree reduction of 8 numbers, as sum.comp does it in shared memory. In each round, thread t adds the value half a row away into its own, then all threads wait at a barrier. log₂ 8 = 3 rounds. -->

### Further reading

- Harris, "Optimizing Parallel Reduction in CUDA", NVIDIA. Seven versions of a GPU sum, each faster than the last. <https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf>
- McCool, Robison and Reinders, *Structured Parallel Programming: Patterns for Efficient Computation*, Morgan Kaufmann, 2012. The patterns of this chapter, in depth.
- PyTorch documentation, "Reproducibility": why some GPU operations give different results run to run. <https://docs.pytorch.org/docs/stable/notes/randomness.html>


## 9. From a tape to GPU work

`LeanGrad/Gpu/Plan.lean` turns a tape into a **plan**: buffers and dispatches.

- **Lowering.** Each node becomes one or two dispatches and gets its own
  buffer. Every buffer is written exactly once per run, because the tape is SSA
  and so is the plan. That makes dependencies easy ("who writes buffer b?" has
  one answer) and leaves read-after-write as the only hazard.
- **Dead code.** Starting from the requested outputs, walk back through the
  writers; dispatches never reached are dropped.
- **Levels.** A dispatch's level is one more than the deepest level among the
  writers of its inputs. Dispatches on the same level are independent, so
  sorting by level lets the runtime put one barrier between consecutive
  levels and nowhere else. The unfused perceptron step has 18 dispatches on
  9 levels, so 8 barriers.

<!-- figure: levels | The unfused perceptron step as the planner orders it: 18 dispatches on 9 dependency levels, with a barrier only between levels. -->

`LeanGrad/Gpu/Backend.lean` then records the plan on a backend once, and
`Compiled.run` replays it.

### Further reading

- Cytron, Ferrante, Rosen, Wegman and Zadeck, "Efficiently computing static single assignment form and the control dependence graph", *ACM TOPLAS* 13(4), 1991. The paper behind SSA. <https://doi.org/10.1145/115372.115320>
- Chen et al., "TVM: an automated end-to-end optimizing compiler for deep learning", OSDI 2018. <https://arxiv.org/abs/1802.04799>
- Ansel et al., "PyTorch 2: faster machine learning through dynamic Python bytecode transformation and graph compilation", ASPLOS 2024. How `torch.compile` and Inductor work. <https://doi.org/10.1145/3620665.3640366>
- OpenXLA, the XLA compiler's documentation. <https://openxla.org/xla>


## 10. Making it fast

The rule is to **measure first**: find what limits the program, and only then
change it. Two case studies follow.

### Case 1: the perceptron, a memory-bound step

One training step on X = 131072 × 1024 float32 (512 MiB) costs, on this
machine:

| engine | ms/step | passes over X |
|---|---|---|
| PyTorch eager | 6.66 | 2 |
| `torch.compile` | 5.17 | 2 |
| LeanGrad, one kernel per node | 5.60 | 2 |
| LeanGrad, fused | **2.61** | 1 |

PyTorch and our unfused plan both read X twice: forward in X·w, backward in
Xᵀ·g. That's the whole cost, because everything else is a vector 1,024× smaller.
The faster engines just move those 1 GiB more efficiently.

**Fusion** changes the algorithm instead. Between the two reads, every
operation is *row-local*: row r's numbers depend only on row r. So a single
kernel can load row r once, compute its dot product, run the per-row part of
the forward and backward passes on single numbers, and add the row's
contribution to Xᵀ·g while the row is still in registers. X is read once, and
the step runs about twice as fast as anything that reads it twice.
`LeanGrad/Gpu/Fusion.lean` finds such regions on the tape automatically and
compiles them into a small per-row program that the `rowfused` kernel runs.

<!-- figure: fusion | Why fusion halves the time of this step. Unfused, X is read by the forward matvec and again by the backward mattvec. Fused, each row is read once and everything between the two reads happens in registers. -->

Getting the fused kernel fast took three measured steps (the full story is
in lesson 8):

1. **The interpreter was slow** (141 GB/s). Reading the machine code
   (`RADV_DEBUG=shaders`) showed why: indexing registers with values read from
   memory compiled into branch trees, 3,607 instructions in all, 654 of them
   compares.
2. **Specialization constants** gave the program to the driver's compiler as
   constants. It unrolled the interpreter and folded every branch, leaving 777
   instructions: 154 GB/s.
3. **Launch size.** A sweep over the number of subgroups found the best
   launch: 448 to 512 subgroups, 2.69 ms. Fewer leave memory idle (256: 3.31
   ms). More don't all fit on the GPU at once (occupancy), so the extras wait
   for a second round, and each adds partial results to combine (1024: 3.27
   ms). Along the way, a build bug meant one "improvement" was never actually
   compiled, and its "no effect" measurement was wrong. Lesson 8 tells the
   story: always check that the code you measure is the code you changed.

### Case 2: the matrix product, a compute-bound kernel

C = A·B for n × n matrices does 2n³ operations on 3n² numbers, so each number
can be reused about n times. The naive kernel (one thread per entry of C)
reads every input from memory again at each use, and is far from the
hardware's capability. The **tiled** kernel (`gemm.comp`):

- each workgroup computes a 64 × 64 tile of C;
- it walks the inner dimension 16 at a time, loading a 64 × 16 block of A and
  a 16 × 64 block of B into shared memory once;
- each of its 256 threads computes a 4 × 4 block of the tile from those, in
  registers.

<!-- figure: tiling | The tiled kernel. The shaded rows of A and columns of B produce the dark tile of C. At each step the workgroup copies one 64 × 16 slice of A and one 16 × 64 slice of B (dark) into shared memory, and every thread updates its 4 × 4 block of the tile. -->

So every number loaded from memory is used 64 times from shared memory and
every number in shared memory 4 times from registers. Measured, in GFLOP/s
(ours in float32; PyTorch in float32 and in bfloat16):

| n | naive | tiled | PyTorch float32 | PyTorch bfloat16 |
|---|---:|---:|---:|---:|
| 256 | 375 | 544 | 630 | 725 |
| 512 | 879 | **2,567** | 1,156 | 2,076 |
| 1024 | 729 | **4,536** | 1,430 | 14,747 |
| 2048 | 445 | **3,920** | 3,044 | 22,609 |
| 4096 | skipped (too slow) | **3,784** | 3,132 | 23,657 |

Median of three runs. PyTorch's numbers move a lot from run to run (float32
at n = 1024: 572 to 1,932), ours by up to 16%. The tiled kernel matches numpy
within 4e-4 at every size.

<!-- figure: gemm-speed | Measured speed of four ways to multiply n × n matrices (median of three runs, log scale). Our tiled float32 kernel beats PyTorch's float32 from n = 512 on; PyTorch in bfloat16, on the matrix cores, is in another league. -->

In float32, the tiled kernel beats PyTorch from n = 512 on. In bfloat16,
PyTorch is 3 to 6 times faster still, because it uses what this course leaves
for later: the matrix-core instructions (WMMA, exposed in Vulkan as
cooperative matrices), which multiply small blocks of 16-bit numbers in one
instruction. Production GEMMs also use double buffering (loading the next
tile while computing the current one), careful register allocation, and
per-GPU tuning.

### Further reading

- Futamura, "Partial evaluation of computation process: an approach to a compiler-compiler", *Higher-Order and Symbolic Computation* 12, 1999 (a reprint of the 1971 paper). Specializing an interpreter to its program yields a compiler: lesson 8's step 2. <https://doi.org/10.1023/A:1010095604496>
- Volkov and Demmel, "Benchmarking GPUs to tune dense linear algebra", SC 2008. Register blocking and the classic analysis of GPU GEMM. <https://doi.org/10.1109/SC.2008.5214359>
- Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog". A GEMM taken from naive to fast in measured steps. <https://siboehm.com/articles/22/CUDA-MMM>
- AMD GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA": the matrix-core instructions. <https://gpuopen.com/learn/wmma_on_rdna3/>
- Khronos, VK_KHR_cooperative_matrix: matrix cores from Vulkan. <https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html>
- Dao et al., "FlashAttention: fast and memory-efficient exact attention with IO-awareness", 2022. Fusion at LLM scale. <https://arxiv.org/abs/2205.14135>


---

# Part III: Language models

## 11. Text as numbers

A language model predicts the next piece of text. To compute with text, we
cut it into **tokens** and number them.

- **Character-level** (lesson 10's tiny model): each character is a token; the
  vocabulary is the ~155 distinct characters of this repository.
- **Byte-pair encoding** (BPE, real models): start from bytes, repeatedly merge
  the most frequent adjacent pair into a new token. Frequent words become
  single tokens. Qwen's vocabulary has 248,320 entries.

A model can't do arithmetic on token *numbers* (token 51 isn't "more" than
token 50). So the first layer, the **embedding**, looks each token up in a
table E of shape [vocabulary, d] and replaces it with a learned vector of d
numbers (d = 64 for the tiny model, 1,024 for Qwen3.5-0.8B).

The last layer produces one score per vocabulary entry, called a **logit**.
**Softmax** turns scores into probabilities:

    p_i = e^(z_i) / Σ_j e^(z_j)

Higher scores get exponentially more probability, and the probabilities sum
to 1. Subtracting the maximum score first doesn't change the result (it
cancels in the fraction) but avoids overflow.

The training loss is the **cross-entropy**: −log p(the actual next token),
averaged over positions. It is 0 for a confident correct prediction and
grows without bound as the right token's probability goes to 0. Uniform
guessing over V tokens costs log V: 5.04 nats for the tiny model's 155
characters. **Perplexity** is e^(cross-entropy): "as uncertain as choosing
uniformly among this many tokens". Its gradient is famously simple: softmax
minus the one-hot vector of the right token (`cross_entropy.comp`).

<!-- figure: lm | From text to a loss. Characters become token ids, ids become embedding rows, the model turns them into one logit per vocabulary entry, softmax makes probabilities, and the loss is −log of the probability given to the right next character. -->

### Further reading

- Sennrich, Haddow and Birch, "Neural machine translation of rare words with subword units", ACL 2016. Byte-pair encoding for language models. <https://arxiv.org/abs/1508.07909>
- Radford et al., "Language models are unsupervised multitask learners", OpenAI, 2019. GPT-2, and byte-level BPE. <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 6, "Deep Feedforward Networks": section 6.2 derives softmax outputs and the cross-entropy loss. <https://www.deeplearningbook.org/contents/mlp.html>
- Qwen, the Qwen3.5-0.8B-Base model card. <https://huggingface.co/Qwen/Qwen3.5-0.8B-Base>


## 12. The transformer

Almost every current LLM is a stack of **transformer blocks** (Vaswani et al.,
2017) around a **residual stream**: a [T, d] matrix with one row per token
position. Each block *adds* its output to the stream rather than replacing it,
which lets gradients flow through deep stacks unchanged.

    x = embed(tokens)
    for each block:
        x = x + attention(rmsnorm(x))
        x = x + feedforward(rmsnorm(x))
    logits = rmsnorm(x) · W_out

(`python/src/leangrad/transformer.py` is exactly this, built from tape ops.)

<!-- figure: block | One transformer block. Each sub-layer reads a normalized copy of the residual stream and adds its result back, so the stream itself only ever gets additions. -->

**RMSNorm** divides each row by its root mean square, so every token's
vector has about the same size going into each sub-layer. Without it, sizes
drift from layer to layer and training becomes unstable.

**Attention** is how tokens use each other. Each token's vector is projected
three ways:

- a **query** q ("what am I looking for"),
- a **key** k ("what do I contain"),
- a **value** v ("what I'll pass on").

Token t's attention weights are softmax(q_t · k_j / √d_h) over the tokens j,
and its output is the weighted average of their values. The
√d_h keeps the dot products near unit size. A **causal mask** sets the weights
for j > t to zero, so a token can only look at itself and the past: the model
is trained to predict the future, so it must not see it.

<!-- figure: attention | Real attention weights of the trained tiny model (last layer, first head) on the text “the tape is data”. Row t shows how the character at position t spreads its attention over positions 0 to t: the stronger the colour, the more weight. The empty triangle above the diagonal is the causal mask. -->

**Multi-head** attention runs several smaller attentions (4 heads of 16
columns here) side by side, each free to look for different things, and adds
their projected outputs.

**Positions.** Dot products don't know where tokens are. **RoPE** (rotary
position embedding) rotates each query and key by an angle proportional to its
position, in many planes at different frequencies. The dot product of two
rotated vectors then depends on how far apart the tokens are. Its gradient is
simply the opposite rotation (`rope.comp`).

**The feed-forward layer** transforms each token on its own. Modern models use
**SwiGLU**: (silu(x·W1) ⊙ (x·W3))·W2, where silu(x) = x·σ(x) is a smooth gate.

**Costs.** For a model with N parameters, a forward pass costs about 2N
FLOPs per token (a multiply and an add per weight), and training about 6N:
the forward pass plus a backward pass that needs two matrix products for each
one in the forward. Attention adds a term that grows with sequence length.

In LeanGrad every one of these is an op with a hand-written VJP, a CPU
reference and a GPU kernel, and each is gradient-checked. The whole tiny
model is also gradient-checked end to end (lesson 10).

### Further reading

- Vaswani et al., "Attention is all you need", NeurIPS 2017. <https://arxiv.org/abs/1706.03762>
- He, Zhang, Ren and Sun, "Deep residual learning for image recognition", CVPR 2016. Residual connections. <https://arxiv.org/abs/1512.03385>
- Zhang and Sennrich, "Root mean square layer normalization", NeurIPS 2019. <https://arxiv.org/abs/1910.07467>
- Xiong et al., "On layer normalization in the transformer architecture", ICML 2020. Why normalizing before each sub-layer trains better. <https://arxiv.org/abs/2002.04745>
- Su et al., "RoFormer: enhanced transformer with rotary position embedding", 2021. RoPE. <https://arxiv.org/abs/2104.09864>
- Shazeer, "GLU variants improve transformer", 2020. SwiGLU. <https://arxiv.org/abs/2002.05202>
- Elfwing, Uchibe and Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning", 2018. SiLU. <https://arxiv.org/abs/1702.03118>
- Kaplan et al., "Scaling laws for neural language models", 2020. Section 2.1 counts the 2N and 6N FLOPs per token. <https://arxiv.org/abs/2001.08361>
- Yang, Kautz and Hatamizadeh, "Gated delta networks: improving Mamba2 with delta rule", 2024. The linear attention that Qwen3.5 mixes with ordinary attention. <https://arxiv.org/abs/2412.06464>
- Rush, "The Annotated Transformer": the paper, line by line, with code. <https://nlp.seas.harvard.edu/annotated-transformer/>
- Karpathy, nanoGPT: a small, complete GPT training codebase. <https://github.com/karpathy/nanoGPT>


## 13. Training at scale

The tiny model trains with a loop like the perceptron's. Real training adds
techniques that all show up in `python/llm/distill.py` (lesson 13):

- **Adam / AdamW.** Plain gradient descent uses one step size for every
  parameter. Adam keeps running averages of each parameter's gradient and
  squared gradient, and gives every parameter a step of about lr whatever its
  gradient's scale. AdamW adds weight decay (a pull toward zero), applied to
  weight matrices only.
- **Learning-rate schedule.** Warm up linearly for the first few percent of
  steps (Adam's averages start out noisy), then decay along a cosine.
- **Batches and gradient accumulation.** The gradient of a batch is the
  average over its examples. When a batch doesn't fit in memory, run it in
  pieces and add the gradients. Weight every token equally in the step, not
  per piece.
- **Gradient clipping.** If the gradient's overall length exceeds 1, scale it
  down to 1. One bad batch then can't wreck the model.
- **Mixed precision.** Matrix products in **bf16** (16-bit floats with
  float32's exponent range): half the memory traffic, and much faster on
  matrix hardware. The weights and optimizer state stay in float32.
- **Activation checkpointing.** The backward pass needs the forward pass's
  intermediate values (activations), which dominate memory for long
  sequences. Keep only each block's input, and recompute the rest during the
  backward pass: about 30% more compute for a fraction of the memory.
- **Chunked loss.** The logits for 8k positions over a 248k vocabulary would
  take 8 GB in float32. Compute the output layer and the loss a chunk of
  positions at a time, recomputed in the backward pass. This is the fusion
  idea of chapter 10 again: don't store what you can cheaply recompute.
- **Evaluation** on held-out data the model never trained on. Training loss
  alone can't tell learning from memorizing.

<!-- figure: schedule | The learning-rate schedule of the distillation run (distill.py's lr_at): a linear warmup over the first 5% of steps, then a cosine down to 10% of the peak learning rate of 3·10⁻⁵. -->

### Further reading

- Kingma and Ba, "Adam: a method for stochastic optimization", ICLR 2015. <https://arxiv.org/abs/1412.6980>
- Loshchilov and Hutter, "Decoupled weight decay regularization", ICLR 2019. AdamW. <https://arxiv.org/abs/1711.05101>
- Loshchilov and Hutter, "SGDR: stochastic gradient descent with warm restarts", ICLR 2017. Cosine schedules. <https://arxiv.org/abs/1608.03983>
- Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour", 2017. Learning-rate warmup. <https://arxiv.org/abs/1706.02677>
- Liu et al., "On the variance of the adaptive learning rate and beyond", ICLR 2020. Why Adam needs warmup. <https://arxiv.org/abs/1908.03265>
- Pascanu, Mikolov and Bengio, "On the difficulty of training recurrent neural networks", ICML 2013. Gradient clipping. <https://arxiv.org/abs/1211.5063>
- Micikevicius et al., "Mixed precision training", ICLR 2018. <https://arxiv.org/abs/1710.03740>
- Kalamkar et al., "A study of BFLOAT16 for deep learning training", 2019. <https://arxiv.org/abs/1905.12322>
- Chen, Xu, Zhang and Guestrin, "Training deep nets with sublinear memory cost", 2016. Activation checkpointing. <https://arxiv.org/abs/1604.06174>
- Hsu et al., "Liger Kernel: efficient Triton kernels for LLM training", 2024. The fused linear cross-entropy. <https://arxiv.org/abs/2410.10989>


## 14. Generating text

To generate text, a model **decodes** autoregressively. It reads the text so
far, produces probabilities for the next token, **samples** one, appends it,
and repeats.

**Sampling.**
- *Greedy* (always the most likely token) is repetitive.
- *Temperature* divides the logits before softmax: below 1 it sharpens the
  distribution, above 1 it flattens it.
- *Top-k* and *top-p* keep only the most likely tokens.

**The KV cache.** In a causal transformer, an earlier token's keys and values
never change. So instead of rerunning the whole sequence for each new token,
keep them in a cache, and process only the new token, attending over the
cache. The work per token drops from a whole sequence's worth to one token's.

<!-- figure: kvcache | One decoding step with a KV cache. The new token's query is compared with every cached key, the softmax of those scores weights the cached values, and only row t (the new token's key and value) is computed this step. -->

**Why decoding is different.** One token's work is tiny: one row through
every weight matrix. So decoding is limited by reading the weights once per
token (memory-bound), or, for a model as small as ours, by kernel launches and
the delays between dependent steps (latency-bound). Two fixes follow:
- **Fusion.** `decode_block.comp` runs a whole transformer block for one token
  in a single dispatch.
- **Batching.** Serving systems decode many requests at once, sharing each
  weight read.

| decoder (lesson 11's tiny model) | tokens/s |
|---|---:|
| no cache: rerun the whole window for every token | 1,049 |
| KV cache + one fused block kernel per layer | 6,897 (6.6×) |

Median of four runs. At this size a quarter of each token's time is fixed:
submitting the work and waiting for it (33 µs of about 130).

**Quantization.** Since decoding reads every weight per token, smaller
weights mean faster decoding and bigger models in the same memory. **GGUF**,
llama.cpp's file format, stores weights in blocks of, say, 32 numbers that
share a scale. In Q4_K each number keeps 4 bits: 4.5 bits per weight with
the scales. Files mix types: the teacher in lesson 13 keeps some tensors at
higher precision, so its 35 billion parameters take 22.1 GB, about 5 bits
each.

**Mixture of experts (MoE).** That teacher is "35B-A3B": each layer has
256 feed-forward "experts", and a small router picks 8 per token (plus one
shared expert that every token uses).
All 35B weights must sit in memory, but each token uses only about 3B, so it
computes like a 3B model and knows like a much bigger one.

### Further reading

- Holtzman, Buys, Du, Forbes and Choi, "The curious case of neural text degeneration", ICLR 2020. Why greedy text repeats itself, and top-p sampling. <https://arxiv.org/abs/1904.09751>
- Fan, Lewis and Dauphin, "Hierarchical neural story generation", ACL 2018. Top-k sampling. <https://arxiv.org/abs/1805.04833>
- Pope et al., "Efficiently scaling transformer inference", MLSys 2023. The KV cache and why decoding is memory-bound. <https://arxiv.org/abs/2211.05102>
- Kwon et al., "Efficient memory management for large language model serving with PagedAttention", SOSP 2023. vLLM, batching and paged caches. <https://arxiv.org/abs/2309.06180>
- Shazeer et al., "Outrageously large neural networks: the sparsely-gated mixture-of-experts layer", ICLR 2017. <https://arxiv.org/abs/1701.06538>
- Fedus, Zoph and Shazeer, "Switch transformers: scaling to trillion parameter models with simple and efficient sparsity", *JMLR* 23, 2022. <https://arxiv.org/abs/2101.03961>
- ggml, the GGUF file format specification. <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
- Hugging Face, "GGUF": the quantization types and their bits per weight. <https://huggingface.co/docs/hub/gguf>
- llama.cpp. <https://github.com/ggml-org/llama.cpp>


## 15. Teaching a model: fine-tuning, distillation, reinforcement learning

A model pretrained on text imitates text. Turning it into something useful
takes further training, in three main styles.

**Supervised fine-tuning (SFT).** Train on examples of the behaviour you
want, such as questions with good answers, with the ordinary cross-entropy
loss on the answer tokens.

**Distillation.** A big **teacher** model gives, at every position, its whole
probability distribution over the next token, and the small **student** is
trained to match it (lesson 13). Those soft targets carry more information than
one correct token: which wrong answers were nearly right, and how sure to be.
Hinton called this "dark knowledge" in 2014 talks that preceded the paper
(Hinton, Vinyals and Dean, 2015). The loss is the **KL
divergence** KL(teacher ‖ student) = Σ p_T (log p_T − log p_S), zero when the
two distributions match. Storing 248k probabilities per position is
impossible at scale, so we keep the teacher's top 32 tokens plus one "tail"
bucket for the rest.

<!-- figure: distill | The distillation pipeline of lesson 13. The teacher runs once over the training text and its top-32 log-probabilities are saved. Training then needs only the student and those files. -->

In lesson 13, one epoch over 4,000 chats (1.27 million answer tokens, 33
minutes here) moved the 0.8B student 7% closer to the 35B teacher (held-out
KL from 0.543 to 0.503 nats per token) and lowered its cross-entropy on real
answers from 1.385 to 1.343 (the teacher's: 1.032). Its greedy answers changed
style more than substance, and one got worse. An average can improve while a
sample regresses, which is why evaluation needs many samples, not a few.

**Reinforcement learning (RL).** Here no one shows the right answer. The model
generates, a **reward** scores the result, and training makes high-reward
generations more likely (lesson 12). The basic estimator is the **policy
gradient**: increase log p of each generated token in proportion to how good
its sequence was relative to a baseline. **GRPO** samples a group of answers
to the same prompt and uses the group's average reward as the baseline, with
no extra value network. Where the reward comes from:
- **RLHF** (reinforcement learning from human feedback): a model of human
  preferences;
- **RLVR** (verifiable rewards): a checker, such as a math answer key or unit
  tests. This is how today's "reasoning" models are trained.
- **DPO** skips RL by training directly on preference pairs.

<!-- figure: grpo | One GRPO step. Each sample's advantage says how much better than its group it scored; the update raises the log-probability of above-average samples and lowers the rest. -->

Optimizing a reward will exploit any flaw in it (**reward hacking**). A
**KL penalty** that keeps the model close to its starting point is the
standard defence. In lesson 12, `--beta 0` shows what happens without it.

In lesson 12's experiment the reward counts the word "the". Without the
penalty (β = 0), and with too weak a one (β = 0.05), the tiny model learns to
write nothing but "the the the" within 20 steps: maximum reward, no language.
At β = 0.2 the reward still rises from 0.14 to 4.8 per continuation while the
text stays the model's own.

### Further reading

- Hinton, Vinyals and Dean, "Distilling the knowledge in a neural network", 2015. <https://arxiv.org/abs/1503.02531>
- Buciluǎ, Caruana and Niculescu-Mizil, "Model compression", KDD 2006. The earlier idea of training a small model on a big one's outputs. <https://doi.org/10.1145/1150402.1150464>
- Wei et al., "Finetuned language models are zero-shot learners", ICLR 2022. Instruction tuning, a form of supervised fine-tuning. <https://arxiv.org/abs/2109.01652>
- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* 8, 1992. REINFORCE, the policy gradient. <https://doi.org/10.1007/BF00992696>
- Schulman et al., "Proximal policy optimization algorithms", 2017. PPO. <https://arxiv.org/abs/1707.06347>
- Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning in open language models", 2024. Introduces GRPO. <https://arxiv.org/abs/2402.03300>
- Christiano et al., "Deep reinforcement learning from human preferences", NeurIPS 2017. <https://arxiv.org/abs/1706.03741>
- Ziegler et al., "Fine-tuning language models from human preferences", 2019. The KL penalty for language models. <https://arxiv.org/abs/1909.08593>
- Stiennon et al., "Learning to summarize from human feedback", NeurIPS 2020. <https://arxiv.org/abs/2009.01325>
- Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022. RLHF for assistants. <https://arxiv.org/abs/2203.02155>
- Lambert et al., "Tülu 3: pushing frontiers in open language model post-training", 2024. Names RL with verifiable rewards. <https://arxiv.org/abs/2411.15124>
- DeepSeek-AI, "DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning", 2025. <https://arxiv.org/abs/2501.12948>
- Rafailov et al., "Direct preference optimization: your language model is secretly a reward model", NeurIPS 2023. <https://arxiv.org/abs/2305.18290>
- Amodei et al., "Concrete problems in AI safety", 2016, and Skalse et al., "Defining and characterizing reward hacking", NeurIPS 2022. <https://arxiv.org/abs/1606.06565>, <https://arxiv.org/abs/2209.13085>


---

# Part IV: The tools around the work

## 16. Lean, for this repository

Lean 4 is a programming language and a proof assistant. You can write a
program in it, and also state and prove facts about that program, and the
compiler checks the proofs. This repository uses it as a programming language
so far; the readme's long-term goal is to prove the autodiff engine correct.
What you need to read the code:

- **`def f (x : Nat) : Nat := x + 1`** defines a function. Types follow
  colons.
- **`structure`** is a record type (a struct), **`inductive`** a tagged union
  (an enum whose cases carry data). `Op` in `Tape.lean` is an inductive with
  one case per operation; `match` picks the case and names its fields.
- **Purity.** Functions can't have side effects; `IO α` marks a computation
  that can (print, call C, fail).
- **`do` notation** writes such computations sequentially. Inside `do`, the
  following work:
  - `let x ← action` runs an action and names its result;
  - `let mut` and `for` give imperative-style loops (inside `Id.run do` for
    pure code).
- **Monads**, briefly: `Trace := StateT Tape (Except String)` means "a
  computation that reads and updates a tape, and may fail with a message".
  `do` notation hides the plumbing, so the builders in `Tape.lean` read like
  ordinary code.
- **Modules.** `module` + `public section` means only public declarations are
  visible to importers. `namespace LeanGrad` prefixes names.
- **FFI.** `@[extern "c_name"] opaque f : ...` declares a function implemented
  in C (`gpu/lean_vk.c`). Lean objects are reference-counted: `@&` marks a
  borrowed argument.
- **Lake** is the build tool. `lakefile.lean` is itself Lean code: it defines
  the library, the executables, and custom targets that compile GLSL and C.

### Further reading

- de Moura and Ullrich, "The Lean 4 theorem prover and programming language", CADE-28, 2021. <https://doi.org/10.1007/978-3-030-79876-5_37>
- Christiansen, *Functional Programming in Lean*: Lean as a programming language, from the start. <https://lean-lang.org/functional_programming_in_lean/>
- *Theorem Proving in Lean 4*: the other half, proofs. <https://lean-lang.org/theorem_proving_in_lean4/>
- *The Lean Language Reference*, "Source Files and Modules" (the module system and `public section`) and "Foreign Function Interface". <https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/>, <https://lean-lang.org/doc/reference/latest/Run-Time-Code/Foreign-Function-Interface/>


## 17. Reproducible environments: Nix and uv

A project like this needs exact versions of many tools: the Vulkan loader,
glslc, Kompute, llama.cpp, a Python, and PyTorch built for ROCm.

- **Nix** builds every package from a precise recipe into its own directory
  (`/nix/store/<hash>-name`), so versions never clash, and `shell.nix`
  describes the environment that `nix-shell` builds. It uses your system's
  nixpkgs channel, so versions follow that channel; pinning nixpkgs to one
  commit would make it exactly reproducible anywhere. NixOS, the
  operating system here, is built the same way. `nix/kompute.nix` shows how to
  adjust a package: build options, a patch, a Python module.
- **uv** manages the Python project: `python/pyproject.toml` lists
  dependencies in groups (`bench`, `llm`, `test`), and `uv.lock` pins exact
  versions. PyTorch comes from pytorch.org's official ROCm index. uv is told to
  use Nix's Python, because interpreters downloaded by uv can't run on NixOS.
- Native libraries that Python wheels expect (libstdc++, zlib) are put on
  `LD_LIBRARY_PATH` by the shell, again because NixOS has no global `/usr/lib`.

### Further reading

- Dolstra, *The Purely Functional Software Deployment Model*, PhD thesis, Utrecht University, 2006. The idea behind Nix. <https://edolstra.github.io/pubs/phd-thesis.pdf>
- nix.dev, "Towards reproducibility: pinning Nixpkgs": the one step that makes a shell exactly reproducible. <https://nix.dev/tutorials/first-steps/towards-reproducibility-pinning-nixpkgs>
- uv documentation, "Managing dependencies": dependency groups and the lockfile. <https://docs.astral.sh/uv/concepts/projects/dependencies/>
- NixOS Wiki, "Python quickstart using uv": why uv's downloaded Pythons don't run on NixOS. <https://wiki.nixos.org/wiki/Python_quickstart_using_uv>
- PyTorch, "Start Locally": the official wheels, including ROCm. <https://pytorch.org/get-started/locally/>


## 18. How the repository fits together

Follow one training step of the perceptron through every layer:

1. `Examples/Perceptron.lean` builds a tape with the builders in
   `LeanGrad/Tape.lean`, then appends the backward pass with `grad`
   (`LeanGrad/Autodiff.lean`).
2. `LeanGrad/Cpu.lean` evaluates it in float64 as the reference;
   `LeanGrad/GradCheck.lean` checks the gradients against central differences.
3. `Gpu.compile` (`LeanGrad/Gpu/Backend.lean`) asks `Plan.ofTape`
   (`LeanGrad/Gpu/Plan.lean`) for buffers and dispatches. `Fusion.find`
   (`LeanGrad/Gpu/Fusion.lean`) turns the matvec … Xᵀg region into one
   `rowfused` pass.
4. The backend (`LeanGrad/Gpu/Vulkan.lean`) calls C through `gpu/lean_vk.c`.
   `gpu/tape_vk.c` creates buffers and pipelines and records the command
   buffer, with the kernels' SPIR-V compiled in from `gpu/kernels/` by
   `lakefile.lean`.
5. Each step, the example writes w and b into their buffers, replays the
   recording, reads the gradients, and updates w and b.

<!-- figure: map | One training step of the perceptron, through the files that handle it. -->

Python mirrors steps 1 to 5 file for file (`python/src/leangrad/`), driving the
same C runtime through ctypes. That's why Lean and Python print identical
numbers. On top of the engine, `leangrad/transformer.py` builds a language
model and `leangrad/infer.py` generates with it, while `python/llm/` does the
same with real models and real tools.

The checks run at three levels:
- every op: `lake exe check`, `uv run --group test pytest`;
- the perceptron and transformer examples check their gradients and GPU
  results against the CPU before training, and the decoder checks itself
  against the training tape;
- the benchmarks `gemm.py` and `perceptron.py` check their results against
  numpy and PyTorch before timing (`fusion_slots.py` and `decode.py` time
  kernels that the other checks cover).

### Further reading

- *The Lean Language Reference*, "Foreign Function Interface" and "Lake". <https://lean-lang.org/doc/reference/latest/Run-Time-Code/Foreign-Function-Interface/>, <https://lean-lang.org/doc/reference/latest/Build-Tools-and-Distribution/Lake/>
- Python documentation, `ctypes`: calling C from Python. <https://docs.python.org/3/library/ctypes.html>


---

# Glossary

- **Activation**: an intermediate value computed in the forward pass (and kept
  for the backward pass).
- **Adam / AdamW**: optimizers with per-parameter step sizes from running
  averages of the gradient and its square; AdamW adds decoupled weight decay.
- **Adjoint**: ∂L/∂(a node's value): the gradient flowing back into a node.
- **Advantage**: in RL, how much better a sample's reward is than a baseline.
- **Attention**: tokens combining each other's values, weighted by
  query-key similarity.
- **Autoregressive**: generating one token at a time, each conditioned on the
  previous ones.
- **Backpropagation**: reverse-mode automatic differentiation applied to
  neural networks.
- **Bandwidth**: bytes per second between memory and processor.
- **Barrier**: a synchronization point: work after it sees all writes before it.
- **bf16**: 16-bit float with float32's exponent range (8 bits) and a 7-bit
  mantissa.
- **Binding**: a numbered slot through which a kernel accesses a buffer.
- **Buffer**: an array in GPU-accessible memory.
- **Causal mask**: zeroing attention to future positions.
- **Chain rule**: the derivative of a composition is the product of the parts'
  derivatives.
- **Coalescing**: neighbouring threads accessing neighbouring addresses, so
  accesses merge into few memory transactions.
- **Command buffer**: recorded GPU work, submitted to a queue.
- **Compute unit (CU)**: one of the GPU's cores; runs workgroups.
- **Cross-entropy**: −log of the probability given to the right answer.
- **Decode**: generating tokens with a trained model.
- **Derivative**: the slope of a function at a point.
- **Dispatch**: one kernel launch over a grid of workgroups.
- **Distillation**: training a student to match a teacher's output
  distributions.
- **Embedding**: a learned vector per token, looked up from a table.
- **Epoch**: one pass over the training data.
- **Fence**: a flag the GPU sets when submitted work finishes.
- **FLOP**: a floating-point operation; FLOP/s, operations per second.
- **Fusion**: merging several operations into one kernel to avoid memory
  round trips.
- **GEMM**: general matrix-matrix multiplication.
- **GGUF**: llama.cpp's model file format, usually quantized.
- **GLSL**: the C-like language our kernels are written in.
- **Gradient**: the vector of partial derivatives; points uphill.
- **Gradient checking**: comparing analytic gradients with finite differences.
- **GRPO**: group relative policy optimization: policy gradient with a
  per-prompt group as the baseline.
- **KL divergence**: a measure of how one probability distribution differs
  from another; 0 when equal.
- **KV cache**: stored keys and values of earlier tokens, so decoding doesn't
  recompute them.
- **Kernel**: a function the GPU runs in parallel over many threads.
- **Learning rate**: the step size of gradient descent.
- **Logit**: an unnormalized score; softmax turns logits into probabilities.
- **Loss**: the number training makes small.
- **Memory-bound / compute-bound**: limited by bytes moved / by arithmetic.
- **MoE (mixture of experts)**: a layer where a router sends each token to a
  few of many sub-networks.
- **Occupancy**: how many subgroups are resident on a compute unit at once,
  as a share of the most it can hold.
- **Parameter**: a number the training adjusts (a weight).
- **Perplexity**: e^(cross-entropy).
- **Pipeline**: a kernel compiled for a specific GPU (and specialization
  constants).
- **Policy gradient**: raising the log-probability of actions in proportion to
  their (relative) reward.
- **Push constants**: small kernel arguments stored in the command buffer.
- **Quantization**: storing numbers with fewer bits.
- **Queue**: where command buffers are submitted.
- **Residual stream**: the per-token vector every transformer block adds to.
- **Reverse mode**: automatic differentiation from the output backwards; one
  pass gives all gradients.
- **RMSNorm**: dividing a vector by its root mean square.
- **RoPE**: rotary position embedding: position-dependent rotations of queries
  and keys.
- **Roofline**: time ≥ max(bytes / bandwidth, FLOPs / peak).
- **Shared memory (LDS)**: fast on-chip memory shared by a workgroup.
- **Sigmoid**: σ(z) = 1 / (1 + e^(−z)), squashing to (0, 1).
- **SiLU / SwiGLU**: x·σ(x), and the gated feed-forward layer built on it.
- **Softmax**: exponentiate and normalize: scores to probabilities.
- **Specialization constants**: kernel constants fixed when the pipeline is
  compiled.
- **SPIR-V**: the portable bytecode Vulkan kernels are shipped in.
- **SSA**: static single assignment: every value assigned exactly once.
- **Subgroup (wave, warp)**: threads that execute in lockstep.
- **Tape**: the recorded list of operations of a computation.
- **Temperature**: divides logits before sampling; sharpens or flattens.
- **Tensor**: an n-dimensional array with a shape.
- **Token / tokenizer**: a unit of text / the program that cuts text into
  tokens.
- **Transformer**: the architecture of current LLMs: attention + feed-forward
  blocks on a residual stream.
- **VJP**: vector-Jacobian product: an op's rule for passing gradients back.
- **Vulkan**: the cross-vendor API for GPU graphics and compute.
- **Workgroup**: a block of threads that share memory and can synchronize.
- **Zero-copy**: CPU and GPU using the same memory, no transfers.
