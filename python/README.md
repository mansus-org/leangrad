# python/: the Python twin, the transformer track, and the LLM track

A uv project (`pyproject.toml`, `uv.lock`). Everything runs inside `nix-shell`
from this directory with `uv run`; uv creates `.venv/` on first use. Build the
GPU runtime first, from the repository root: `lake build tape_vk spirv`.

## src/leangrad/: the engine

The Lean engine's twin, file for file and node for node (the two print the
same numbers), plus the transformer track:

| module | what | Lean twin | lesson |
|---|---|---|---|
| `tape.py` | `Tape`: build computations, with shape checks | `LeanGrad/Tape.lean` | 1 |
| `autodiff.py` | `grad`: append the backward pass | `LeanGrad/Autodiff.lean` | 2 |
| `cpu.py` | float64 reference interpreter (numpy) | `LeanGrad/Cpu.lean` | 3 |
| `gradcheck.py` | central differences, error metric, test data | `LeanGrad/GradCheck.lean` | 3 |
| `gpu/fusion.py`, `gpu/plan.py`, `gpu/backend.py` | fusion, lowering and scheduling, record-and-replay | `LeanGrad/Gpu/*.lean` | 6, 8 |
| `gpu/vulkan.py`, `gpu/kompute.py` | the two GPU backends | `LeanGrad/Gpu/Vulkan.lean`, `Kompute.lean` | 4 |
| `transformer.py` | a small language model built from tape ops | | 10 |
| `infer.py` | generating text: KV cache, fused decode kernel, sampling | | 11 |

## Programs

| command | what | lesson |
|---|---|---|
| `uv run --group test pytest` | every op's gradient and GPU result (`tests/test_engine.py`); `LEANGRAD_DEVICE=1` for llvmpipe | 3 |
| `uv run examples/perceptron.py [--backend vulkan\|kompute] [--no-fuse]` | the perceptron, end to end | 1 to 8 |
| `uv run --group bench bench/perceptron.py` | one training step against PyTorch, 512 MiB of data | 7, 8 |
| `uv run bench/fusion_slots.py` | the fused kernel's launch-size sweep | 8 |
| `uv run --group bench bench/gemm.py` | matrix products: naive, tiled, PyTorch | 9 |
| `uv run examples/transformer.py` | train a character-level transformer on this repository's text | 10 |
| `uv run examples/generate.py` | generate with it: KV cache + fused blocks, checked and timed | 11 |
| `uv run examples/grpo.py` | reinforcement learning with GRPO | 12 |
| `llm/` (see its README) | distill Qwen3.6-35B-A3B into Qwen3.5-0.8B with PyTorch and llama.cpp | 13 |

## Dependency groups

- no group: numpy only (the engine);
- `test`: pytest;
- `bench`: PyTorch, from pytorch.org's ROCm index (about 18 GB of ROCm libraries);
- `llm`: bench plus transformers, huggingface-hub, pyarrow.

`kp` (Kompute's module) isn't on PyPI in the form we need. It comes from the
Nix shell, through `PYTHONPATH` (see `nix/README.md`).
