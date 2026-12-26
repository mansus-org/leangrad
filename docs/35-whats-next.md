# 35. Twelve projects, in order

When this book started, it asked you for nothing beyond the slope of a line.
Each part since has added to what you can build and check on your own:

- Part I: write a model as a tape, append its backward pass by reverse mode,
  and check every gradient against central differences, in Lean or in Python.
  Add an operation of your own, with its VJP, and train a network with a
  hidden layer.
- Part II: write a GPU kernel in GLSL and run it through a Vulkan runtime you
  have read. Turn a tape into dispatches and barriers, fuse a memory-bound
  training step so that it reads its data once and beats `torch.compile`, tile
  a matrix product so that it reads less, and measure all of it without fooling
  yourself.
- Part III: build a transformer from your own ops, train it, generate from it
  with a KV cache, and clean a data set for a real model.
- Part IV: with PyTorch and llama.cpp, fine-tune and distill a real model;
  improve it with rewards, from a learned model of people's preferences, from
  an answer key and from unit tests run in a sandbox; let it teach itself one
  skill; make it decide where it used to write; shrink it with LoRA and
  quantization; and choose among all of these for a task of your own.
- Part V: read the Lean engine, prove a small compiler pass correct, rebuild
  the environment from its recipes, and find any piece of the repository.

The numbered items below are what the book leaves out, in the order that
builds on what you have; each is a project in its own right. For each one I've
written down why it matters (with the chapter that ran into the problem), where
to start in this repository, and which check or benchmark will tell you that it
works. Don't skip the check. The biggest gain in chapter 29's table, from 18.9%
to 65.9%, shrinks once you set it beside a program that answers "of medium
length" every time without reading a word: that program scores 59.5%.

## GPU compute

1. Turn chapter 16's tiled kernel into a fast GEMM and set it against the
   vendor's. The techniques are matrix-core instructions
   (`VK_KHR_cooperative_matrix`, GLSL `coopmat`), double buffering, vectorized
   loads and per-shape tile choices. Chapter 16 measured the gap: from
   n = 1,024 on, PyTorch in bfloat16, on the matrix cores, is 3 to 6 times
   faster than our float32 kernel, and modern GEMM gets its speed from those
   matrix cores. Start in `gpu/kernels/gemm.comp` with chapter 16's exercises
   2 to 4, and read llama.cpp's Vulkan `mul_mm` shaders only after trying it
   yourself. `python/bench/gemm.py` prints each size's error against numpy
   next to its speed; expect that error to grow with fp16 inputs, and decide
   before you measure how much of it you will accept (chapter 6).
2. Move fewer bits per number. fp16/bf16 storage (`VK_KHR_16bit_storage`)
   halves memory traffic, which is the whole cost of memory-bound work, and
   chapter 21 shows what the two formats can and can't hold. Then quantized
   weights: chapter 30 rounds them and measures the damage, but its products
   still run on unpacked numbers. Unpack the 4-bit blocks *inside* the matmul
   kernel, and the speed follows the size. A first step is chapter 22's
   exercise 4: 8-bit weights, dequantized inside
   `gpu/kernels/decode_block.comp`, after which `python/examples/generate.py`
   measures how far the logits moved from the training tape's and
   `python/bench/decode.py` tells you whether a token got any cheaper.
3. Fuse attention over whole sequences, as FlashAttention does; chapter 22
   fused it for one token. Compute softmax(QKᵀ)V tile by tile without ever
   writing the T × T scores to memory: tiling plus the **online softmax**, a
   running maximum and sum that are corrected as tiles arrive. It is chapter 15's
   lesson, touch memory once, applied to attention. Try the online softmax in
   numpy first: feed one row of scores in blocks, keep the running maximum m
   and sum s, and when a block brings a larger maximum M, multiply s by
   e^(m − M) before adding the block's terms; the result must match the
   softmax of the whole row. Then make it an op with a kernel beside
   `gpu/kernels/softmax.comp`, give it a line in `python/tests/test_engine.py`
   and a case in `Examples/Check.lean`, and it gets the gradient check and the
   GPU check for free.
4. Stop giving every node its own buffer, as our plans do now. Real engines
   reuse memory between values whose lifetimes don't overlap, which is what
   makes long sequences fit; chapter 13's `reuse.py` counts a saving of three
   and a half times for the tiny transformer. Chapter 13's exercise 1 is the
   first step: let buffers with disjoint lifetimes share memory, and extend the
   runtime's hazard tracking to reads, because sharing breaks the SSA property
   and brings write-after-read hazards with it. `uv run --group test pytest`
   and the transformer's GPU-against-CPU check tell you the results survived,
   and the memory you end up with can be compared with the 2.3 MiB that
   `reuse.py` counts.
5. Batch the decoding, and page the KV cache. Serving engines (vLLM,
   llama.cpp's server) decode many requests at once and manage cache memory in
   pages. Chapter 22 explains why: decoding is limited by bandwidth, a batch shares
   each read of the weights among all its requests, and for a model as small
   as ours generating many sequences per run would be a bigger win than faster
   kernels. Start with chapter 22's exercise 3 (B sequences, caches B times as
   large, one dispatch per block for all of them), check every sequence's
   logits against the training tape as `python/examples/generate.py` does for
   one, and report tokens per second both per sequence and in total.

## ML

6. Move the optimizer to the GPU: a fused AdamW kernel (one pass over
   parameters, gradients and both moments) instead of numpy on the host.
   Chapter 20's training runs Adam on the CPU, which is why the parameters are
   written to the GPU at the start of every step. The `Adam` class in
   `python/examples/transformer.py` is your slow reference (AdamW with its
   weight decay at 0 is the same Adam): run both on the same gradients for a
   few steps and compare the parameters, as chapter 6 compares everything, then
   compare the losses and the tokens per second with chapter 20's run.
7. Grow chapter 20's model until GEMM dominates, and compare it with an
   equivalent PyTorch model step for step. At its present size it can't fill
   the GPU: chapter 16 found that its 128 × 64 × 16 products, in 64 × 64
   tiles, make one or two workgroups for 40 compute units. Change `Config` in
   `python/src/leangrad/transformer.py` (chapter 20's exercise 3 starts at
   d = 128 and 4 blocks) and watch the tokens per second that
   `python/examples/transformer.py` prints. Its checks before training still
   tell you the model is right, and a PyTorch model started from the same
   weights should follow the same losses, step for step, to within rounding.
8. Fine-tune in more ways than chapter 30's LoRA: LoRA on top of a quantized
   model (QLoRA), on-policy distillation (chapter 26's exercise 4, for which
   `python/llm/teacher.c` already returns everything needed), and DPO (chapter
   27's exercise 6). For QLoRA the parts are on the shelf:
   `python/llm/quantize.py` rounds the frozen weights, `python/llm/lora.py`
   trains A and B beside them, and `python/tests/test_quantize.py` and
   `python/tests/test_lora.py` check each part. Score the result on chapter
   29's test decisions, as `quantize.py` does, and keep in mind that writing
   the rounded weights back as floats, as chapter 30 does, measures the damage
   but saves no memory.
9. Evaluate on the task itself, because perplexity is not quality. Chapter 26
   ended on exactly that: the cross-entropy got better while the palindrome
   got worse, and three answers are anecdotes. Chapter 27 scores maths answers
   exactly; do the same for chapter 26's models (base, fine-tuned, distilled
   and teacher). `python/llm/scoring.py` already turns an answer into a
   reward, tested by `python/tests/test_scoring.py`, and `python/llm/rlvr.py`
   scores 500 test problems with it, so point the same scoring at chapter 26's
   students first. With 500 problems each score has a standard error of about
   2 points (chapter 27), and a difference of a point or two settles nothing.
10. Split training across machines: data, tensor and pipeline parallelism, and
    what each one has to communicate per step. Chapter 21 counts it for a ring
    of four pretend machines. Measuring it takes more than one GPU; counting it
    doesn't. Extend `python/mine/parallel.py` to split one matrix product by
    columns across four pretend machines, count what each has to send per
    layer, and check it the way the ring was checked: the split result must
    match one machine's to float64's last digits.

## Proofs: the project's objective

The readme sets this repository's objective: an autodiff library that is
mathematically proven, as far as that is possible, with formal proofs for the
core of the engine. I wrote the engine in Lean partly for this and partly to
understand Lean and backprop properly (the readme says both in its first
line), and none of the proofs is done yet. `lakefile.lean` already requires
Mathlib, Lean's library of mathematics, and keeps it out of the engine itself,
which is pure Lean.

11. Define each op's real semantics over Mathlib's ℝ, not `Float`, and prove
    each `vjp` rule correct, with Mathlib's `fderiv` as the target. Then prove
    `grad` correct by induction on the tape. Chapter 32 showed why the real
    numbers come first: for floats, even 0 · e = 0 is false. Start with `add`
    and `mul` in a file of your own, and you'll know it works the way you
    knew `Simplify.lean` did: Lean accepts the file, and rejects it when you
    break a rule on purpose.
12. Prove that the compiler passes preserve meaning: `prune`, `byLevel` (any
    topological order gives the same values), and fusion (chapter 15, exercise
    4). Lean suits this well, because the passes and their proofs are written
    in the same language. The first step is chapter 32's exercise 3: before
    you can state that `prune` in `LeanGrad/Gpu/Plan.lean` doesn't change the
    outputs, you need a meaning for a plan (an evaluator of its dispatches),
    and I'd expect that definition to be half the work.

## The habits

Whichever project you pick, take the habits along; they are the part of this
book I'd most like you to keep. Measure before and after, and compare A with A
first, so that you know how large your noise is (chapter 14). Every fast path
needs a slow one you trust behind it: the float64 interpreter of chapter 6, the
training tape behind chapter 22's decoder, the one machine behind chapter 21's
four. When the two disagree, the fast one is wrong until proven otherwise.
Before you believe a number about a model, read its config file; most sizes in
chapter 23 are a line in one, and chapter 26 checked that teacher and student
share a vocabulary before training anything. Test on data the model hasn't
seen, and on the task you care about (chapters 21, 27 and 30). And write the
hardware, the driver and the versions down next to every number (chapter 33),
because the same program can give slightly different numbers on another GPU,
and the machine's driver isn't in the lockfile.

This book checked everything it measured, and each of those checks says that a
result is right for the inputs that were tried. Chapter 32's
`simplify_correct` holds for every integer and every formula, including the
ones nobody thought to try, and items 11 and 12 ask for that guarantee about
the engine's own gradients and compiler passes.

## Further reading

- Khronos, VK_KHR_cooperative_matrix: matrix cores from Vulkan. <https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html>
- Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog". A GEMM taken from naive to fast in measured steps. <https://siboehm.com/articles/22/CUDA-MMM>
- Dao et al., "FlashAttention: fast and memory-efficient exact attention with IO-awareness", 2022. Fusion at LLM scale. <https://arxiv.org/abs/2205.14135>
- Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018. The running maximum and sum, in one pass. <https://arxiv.org/abs/1805.02867>
- Kwon et al., "Efficient memory management for large language model serving with PagedAttention", SOSP 2023. vLLM, batching and paged caches. <https://arxiv.org/abs/2309.06180>
- Loshchilov and Hutter, "Decoupled weight decay regularization", ICLR 2019. AdamW. <https://arxiv.org/abs/1711.05101>
- Karpathy, nanoGPT: a small, complete GPT training codebase, to compare with `transformer.py`. <https://github.com/karpathy/nanoGPT>
- Dettmers et al., "QLoRA: efficient finetuning of quantized LLMs", 2023. <https://arxiv.org/abs/2305.14314>
- Rafailov et al., "Direct preference optimization: your language model is secretly a reward model", NeurIPS 2023. <https://arxiv.org/abs/2305.18290>
- Shoeybi et al., "Megatron-LM: training multi-billion parameter language models using model parallelism", 2019. Tensor parallelism. <https://arxiv.org/abs/1909.08053>
- Rajbhandari et al., "ZeRO: memory optimizations toward training trillion parameter models", SC 2020. <https://arxiv.org/abs/1910.02054>
- Huang et al., "GPipe: efficient training of giant neural networks using pipeline parallelism", NeurIPS 2019. <https://arxiv.org/abs/1811.06965>
- The mathlib Community, "The Lean mathematical library", CPP 2020. Lean's mathematics library, described by its authors. <https://arxiv.org/abs/1910.09336>
- *Theorem Proving in Lean 4*: the other half, proofs. <https://lean-lang.org/theorem_proving_in_lean4/>
- Hoefler and Belli, "Scientific benchmarking of parallel computing systems", SC 2015. Twelve rules for reporting performance honestly. <https://doi.org/10.1145/2807591.2807644>
