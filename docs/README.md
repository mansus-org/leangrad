# The course

LeanGrad is a learning codebase. Each piece exists to teach one technique, is
small enough to read in a sitting, and is checked by tests you can rerun after
changing it. The path goes from "what is a gradient, as a program" to "tune a
fused GPU kernel against PyTorch" to "distill a 35B mixture-of-experts model
into a 0.8B one".

Work through it in order. For each lesson, read the files it names, run the
commands, and compare your numbers with the ones in the text. Then do at
least one exercise. Most exercises are checked by `lake exe check`,
`uv run --group test pytest`, or a benchmark.

| # | lesson | you learn | code |
|---|---|---|---|
| | **Part I: automatic differentiation** | | |
| 1 | [The tape](01-tape.md) | computations as data, SSA, how PyTorch and JAX record programs | `LeanGrad/Tape.lean`, `leangrad/tape.py` |
| 2 | [Reverse mode](02-reverse-mode.md) | VJPs, adjoint accumulation, pruning, why training costs 3× a forward pass | `LeanGrad/Autodiff.lean`, `leangrad/autodiff.py` |
| 3 | [Checking](03-checking.md) | reference interpreters, central differences, float error budgets, determinism | `LeanGrad/Cpu.lean`, `GradCheck.lean`, `Examples/Check.lean`, `python/tests/` |
| | **Part II: GPU compute** | | |
| 4 | [A Vulkan runtime](04-vulkan.md) | devices, buffers, pipelines, command buffers, barriers, zero-copy on an APU, record-and-replay | `gpu/tape_vk.c`, `gpu/lean_vk.c`, `leangrad/gpu/vulkan.py` |
| 5 | [Kernels](05-kernels.md) | workgroups and subgroups, coalescing, reductions, two-pass algorithms | `gpu/kernels/` |
| 6 | [Scheduling](06-scheduling.md) | lowering, SSA buffers, dead code, dependency levels, barrier minimization | `LeanGrad/Gpu/Plan.lean`, `Backend.lean` |
| 7 | [Measuring](07-measuring.md) | roofline, memory-bound vs compute-bound, benchmarking hygiene, our numbers vs PyTorch | `python/bench/perceptron.py` |
| 8 | [Fusion](08-fusion.md) | reading memory once, region analysis, row programs, specialization constants, occupancy and the tail effect | `LeanGrad/Gpu/Fusion.lean`, `rowfused.comp` |
| 9 | [GEMM](09-gemm.md) | compute-bound kernels, tiling in shared memory and registers, how far a first GEMM is from a vendor's | `gpu/kernels/gemm.comp`, `python/bench/gemm.py` |
| | **Part III: a transformer on our own engine** | | |
| 10 | [Transformers from ops](10-transformer.md) | embeddings, RMSNorm, RoPE, causal attention, SwiGLU, cross-entropy, each with its gradient | `leangrad/transformer.py`, `python/examples/transformer.py` |
| 11 | [Inference](11-inference.md) | KV caches, sampling, why decoding is latency-bound, a fused decode-block kernel | `leangrad/infer.py`, `decode_block.comp`, `examples/generate.py` |
| 12 | [Reinforcement learning](12-rl.md) | rewards, policy gradients, GRPO's group baseline, KL penalties, reward hacking | `python/examples/grpo.py` |
| | **Part IV: a real LLM, with real tools** | | |
| 13 | [Distilling Qwen](13-distillation.md) | tokenizers and chat templates, GGUF and quantization, logits from llama.cpp, KL distillation, a modern fine-tuning loop | `python/llm/` |
| 14 | [What's next](14-next.md) | what this course leaves out, in the order to learn it | |

Lessons 1 to 8 use one model, the perceptron L = mean((σ(X·w + b) − y)²),
so every new technique is measured on something you already understand.
Lessons 9 to 12 build a small transformer language model from the same
engine: its kernels, its training, its inference, its reinforcement learning.
The engine exists twice, in Lean and in Python, and the two produce the same
tapes and numbers node for node (every op is checked by both `lake exe check`
and the Python tests); the transformer examples are in Python. Lesson 13 uses
PyTorch and llama.cpp on a real 0.8B model: the same ideas at a scale our
engine can't reach, and the reference it would have to beat.

For the story behind all of it, from first principles, read
[the book](book.md) alongside, or its website with figures (`site/`, see
[its README](../site/README.md)).

## Setup

Everything runs inside `nix-shell` (from the repository root). It provides
glslc, the Vulkan loader, Kompute, llama.cpp with Vulkan, and uv with the
right Python. See the readme for the commands.
