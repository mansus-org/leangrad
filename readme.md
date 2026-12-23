# LeanGrad - A micrograd (karpathy like) little autograd library for lean with the objective of being mathematically proven (as much as possible) and for my own understanding of lean, backprop and etc.

## Objectives
[ ] Have a "baseline" of getting the main sdk working and actually doing autograd for scalars
[ ] Have formal proofs for the core part of the engine
[ ] Same thing but for vectors 
[ ] Have a "baseline" of autograd but now for vectors (tensors?)
[ ] Have lean run vector operations on a non-cpu parallel enviroment. NPU, GPU something. 

## What it is now

A learning codebase: machine learning and GPU computing from first principles,
built and measured on a real machine. Nothing is a black box. Each piece is
small enough to read in one sitting, commented for someone who has only
programmed before, and checked by tests you can rerun after changing it.

**Start here:**
- [the course](docs/README.md): 14 lessons, each naming the files to read, the
  commands to run, the numbers to expect, and exercises;
- [the book](docs/book.md): the theory behind all of it, from "what is a
  gradient" to GPUs and transformers, with a glossary;
- [the book's website](https://leangrad.mansus.org): the same book with 20
  figures, generated from `docs/book.md` (how: [site/README.md](site/README.md)).

Four parts:

1. **Autodiff** (Lean, with a Python twin): a tensor tape, reverse mode as a
   tape transformation, a float64 reference interpreter, and gradient checking.
2. **GPU compute** (Vulkan, from scratch): a ~500-line C runtime, GLSL kernels,
   a scheduler, a fusion pass, and a tiled GEMM. One training step of a
   perceptron on 512 MiB runs **2× faster than `torch.compile`** on the same
   GPU, by reading the data once instead of twice.
3. **A transformer on our own engine** (Python): embeddings, RMSNorm, RoPE,
   causal attention, SwiGLU and cross-entropy as ops with gradients and GPU
   kernels. A character-level model trains on this repository's text,
   generates with a KV cache and a fused decode kernel, and learns from rewards
   with GRPO.
4. **A real LLM, with real tools** (PyTorch, llama.cpp): distill Qwen3.6-35B-A3B
   (a 4-bit GGUF) into Qwen3.5-0.8B with a hand-written fine-tuning loop.

## Running

Everything runs inside `nix-shell` from the repository root. It provides glslc,
the Vulkan loader, Kompute, llama.cpp (Vulkan) and uv. The Python project lives
in `python/`.

    lake exe check                          # every op: gradient vs central differences, GPU vs CPU
    lake exe perceptron [--backend=vulkan|kompute] [--device=N] [--fuse=on|off] [--batch=B] [--features=n] [--steps=S]
    lake build tape_vk spirv                # the C runtime and kernels, for Python

    cd python
    uv run --group test pytest              # the same checks in Python
    uv run examples/perceptron.py           # lessons 1 to 8, in Python
    uv run --group bench bench/perceptron.py            # vs PyTorch, 512 MiB
    uv run --group bench bench/gemm.py                  # matrix products vs PyTorch
    uv run examples/transformer.py          # train a small transformer on our engine
    uv run examples/generate.py             # generate with it (KV cache, fused kernel)
    uv run examples/grpo.py                 # reinforcement learning on it
    uv run --group llm llm/data.py          # lesson 13: distill a real LLM, step 1 of 4
                                            # (see python/llm/README.md)

`--device` is a Vulkan device index from `vulkaninfo --summary` (here 0 is the
Radeon 8060S, 1 is llvmpipe on the CPU). Plain `lake build` and the editor need
no Nix shell: the library is pure Lean. The `bench` and `llm` groups install
PyTorch from pytorch.org's ROCm index (about 18 GB of ROCm libraries); lesson 13
downloads about 25 GB of models into `~/.cache/huggingface`.

## Layout

Every directory has a README saying what's inside and in what order to read it.

| path | what |
|---|---|
| `docs/` | the course (`README.md`, lessons `01` to `14`) and the book (`book.md`) |
| `LeanGrad/` | the engine in Lean: tape, autodiff, CPU reference, gradient check, GPU planner, fusion, backends |
| `Examples/` | `Perceptron.lean` (the pipeline end to end) and `Check.lean` (every op, checked) |
| `gpu/` | the Vulkan runtime (`tape_vk.c`), the Lean FFI glue, and every kernel (`kernels/`) |
| `python/src/leangrad/` | the same engine in Python, plus `transformer.py` and `infer.py` |
| `python/tests/`, `python/examples/`, `python/bench/` | checks, examples, benchmarks against PyTorch |
| `python/llm/` | distilling Qwen3.6-35B-A3B into Qwen3.5-0.8B (PyTorch, llama.cpp) |
| `lakefile.lean` | the build: Lean library, kernels (GLSL → SPIR-V), C runtime, executables |
| `site/` | the book as a website: generator, figures, styles |
| `Dockerfile`, `.k3s/`, `.github/` | deploy the website on the mansus.org k3s cluster ([site/README.md](site/README.md)) |
| `shell.nix`, `nix/` | the development environment |
