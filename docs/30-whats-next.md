# 30. What's next, in order

This book covers autodiff, memory-bound GPU work and fusion, a teaching GEMM,
a transformer with its training, inference and RL on our own engine, and, with
real tools, a fine-tune, a distillation, RL on maths problems and a model that
decides. Here is what it leaves out, in the order
that builds on what you have. Each is a project in its own right.

## GPU compute

1. **Fast GEMM.** Chapter 16's kernel versus the vendor's: matrix-core
   instructions (`VK_KHR_cooperative_matrix`, GLSL `coopmat`), double
   buffering, vectorized loads, per-shape tile choices. Read llama.cpp's
   Vulkan `mul_mm` shaders after trying it yourself.
2. **Low precision.** fp16/bf16 storage (`VK_KHR_16bit_storage`) halves memory
   traffic, which is the whole cost of memory-bound work. Then quantized
   weights: dequantize 4-bit blocks inside the matmul, as GGUF's Q4_K does.
   That's how the teacher in chapter 24 fits in 22 GB.
3. **FlashAttention.** Chapter 22 fused attention for one token. For whole
   sequences, compute softmax(QKᵀ)V tile by tile without ever writing the
   T × T scores to memory: tiling plus the "online softmax" (a running max and
   sum, corrected as tiles arrive).
4. **Memory planning.** Our plans give every node its own buffer. Real engines
   reuse memory between values whose lifetimes don't overlap (chapter 13's
   exercise), which is what makes long sequences fit.
5. **Batched decoding and paged KV caches.** Serving engines (vLLM, llama.cpp's
   server) decode many requests at once and manage cache memory in pages.

## ML

6. **Optimizers on the GPU.** A fused AdamW kernel (one pass over parameters,
   gradients and both moments), instead of numpy on the host.
7. **Scaling the transformer.** Grow chapter 20's model until GEMM dominates,
   and compare with an equivalent PyTorch model step for step.
8. **LoRA**, on-policy distillation, DPO (chapter 23's exercise 6): the
   fine-tuning variants used in practice.
9. **Evaluation.** Perplexity is not quality. Chapter 25 scores maths answers
   exactly. Do the same for chapter 24's models: base, fine-tuned, distilled and
   teacher.
10. **Scale.** Data, tensor and pipeline parallelism, and what each one has to
    communicate per step. This needs more than one GPU to measure, but the
    arithmetic is worth doing on paper first.

## Proofs (the readme's objective)

11. Mathlib's ℝ, not `Float`: define each op's real semantics and prove each
    `vjp` rule correct (Mathlib's `fderiv` is the target). Then prove `grad`
    correct by induction on the tape.
12. Prove that the compiler passes preserve meaning: `prune`, `byLevel` (any
    topological order gives the same values), and fusion (chapter 15, exercise
    4). Lean suits this unusually well: the passes and the proofs live in one
    language.
