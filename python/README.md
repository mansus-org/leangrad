# python/: the Python twin, the transformer track, and the LLM track

A uv project (`pyproject.toml`, `uv.lock`). Everything runs inside `nix-shell`
from this directory with `uv run`; uv creates `.venv/` on first use. Build the
GPU runtime first, from the repository root: `lake build tape_vk spirv`.

## src/leangrad/: the engine

The Lean engine's twin, file for file and node for node (the two print the
same numbers), plus the transformer track:

| module | what | Lean twin | chapter |
|---|---|---|---|
| `tape.py` | `Tape`: build computations, with shape checks | `LeanGrad/Tape.lean` | 4 |
| `autodiff.py` | `grad`: append the backward pass | `LeanGrad/Autodiff.lean` | 5 |
| `cpu.py` | float64 reference interpreter (numpy) | `LeanGrad/Cpu.lean` | 6 |
| `gradcheck.py` | central differences, error metric, test data | `LeanGrad/GradCheck.lean` | 6 |
| `gpu/fusion.py`, `gpu/plan.py`, `gpu/backend.py` | fusion, lowering and scheduling, record-and-replay | `LeanGrad/Gpu/*.lean` | 13, 15 |
| `gpu/vulkan.py`, `gpu/kompute.py` | the two GPU backends | `LeanGrad/Gpu/Vulkan.lean`, `Kompute.lean` | 11 |
| `transformer.py` | a small language model built from tape ops | `LeanGrad/Transformer.lean` | 20 |
| `infer.py` | generating text: KV cache, fused decode kernel, sampling | | 22 |

## Programs

| command | what | chapter |
|---|---|---|
| `uv run --group test pytest` | every op's gradient and GPU result (`tests/test_engine.py`); rewards and calibration (`tests/test_scoring.py`), data cleaning, LoRA, quantization, the book's answers; `LEANGRAD_DEVICE=1` for llvmpipe | 6, 26 to 30 |
| `uv run examples/perceptron.py [--backend vulkan\|kompute] [--no-fuse]` | the perceptron, end to end | 4 to 15 |
| `uv run --group bench bench/perceptron.py` | one training step against PyTorch, 512 MiB of data | 14, 15 |
| `uv run bench/fusion_slots.py` | the fused kernel's launch-size sweep | 15 |
| `uv run --group bench bench/gemm.py` | matrix products: naive, tiled, PyTorch | 16 |
| `uv run examples/transformer.py` | train a character-level transformer on this repository's text | 20 |
| `uv run examples/generate.py` | generate with it: KV cache + fused blocks, checked and timed | 22 |
| `uv run examples/grpo.py` | reinforcement learning with GRPO | 25 |
| `llm/` (see its README) | distill Qwen3.6-35B-A3B into Qwen3.5-0.8B with PyTorch and llama.cpp; fine-tune, train with verifiable rewards, and make a System One model; clean data, LoRA, quantize | 26 to 30 |

## Dependency groups

- no group: numpy only (the engine);
- `test`: pytest;
- `bench`: PyTorch, from pytorch.org's ROCm index (about 18 GB of ROCm libraries);
- `llm`: bench plus transformers, huggingface-hub, pyarrow.

`kp` (Kompute's module) isn't on PyPI in the form we need. It comes from the
Nix shell, through `PYTHONPATH` (see `nix/README.md`).
