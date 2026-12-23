# How this book was checked

Every factual claim in the book, the course and the code's comments was
checked twice in December 2026, with two independent kinds of evidence:

- **Claims about the code**: read in the code, then confirmed by running it
  (printed plans, counts, results).
- **Measured numbers**: compared with the raw output of the run that produced
  them, then recomputed from that output or measured again. Where repeated
  runs differ, the text gives the median and the spread.
- **Facts about hardware, models and tools**: from the vendor's or project's
  own documentation, then from a second source: the GPU driver
  (`vulkaninfo`), a model's configuration file, a file's own metadata, the
  installed library's source, or an independent measurement.
- **Statements from the literature**: from the original paper. Every
  reference was resolved through the arXiv API (39 papers) or Crossref (16
  DOIs), and every web page by its title.

A few facts are a single constant or name read straight from the code, with
no run that shows them; those rows say so ("none" in the second column). One
hardware fact had a single publisher; its row says so too.

The machine: AMD Ryzen AI Max+ 395 with its Radeon 8060S, Mesa 26.1.8 (RADV),
PyTorch 2.15 for ROCm 10.0, llama.cpp b9190.

## What the checks changed

| was | now | evidence |
|---|---|---|
| "tens of TFLOP/s" of float32 | 14.8 TFLOP/s, 29.7 with dual issue | AMD: 40 CUs at 2.9 GHz; ROCm docs: 128 or 256 FLOP per CU per cycle |
| roofline crossover "around 100 FLOP per byte" | 60 to 120 | the two peaks over 256 GB/s |
| a DRAM read "takes on the order of a microsecond" | hundreds of clock cycles | AMD GPUOpen, "Occupancy explained"; the microsecond in Chips and Cheese's article is another GPU |
| registers: "~100 floats" | a few hundred at most | GPUOpen's occupancy arithmetic; the fused kernel uses 60 |
| a kernel "slowed down by 11%" with too many subgroups | about 20% | the sweep: 2.69 ms at 512, 3.27 ms at 1,024 |
| Kompute "about 2× slower" on small problems | 1.6× fused, 1.5× unfused | measured twice: 0.064 vs 0.041 ms, 0.066 vs 0.041 ms |
| the runtime is "about 500 lines" | about 550 | `wc -l gpu/tape_vk.c` |
| `rowfused` "3,555" and "728" instructions | 3,607 and 777 | counted in the saved RADV dumps; the current kernel recounts to 777 |
| reverse mode costs "two to three forward passes" | a constant factor: at most about 5 in theory, about 3 in practice | Baur and Strassen, 1983; the 6N/2N FLOP count |
| "every current LLM" is a transformer stack | almost every; Qwen3.5 is a hybrid | Qwen3.5's config: three linear-attention layers per full-attention layer |
| GGUF teacher "about 4.5 bits per weight" | Q4_K is 4.5; this file averages about 5 | ggml's `block_q4_K` (144 bytes per 256 weights); 22.13 GB for 35B weights |
| "hundreds of experts", "a few per token" | 256 experts per layer, 8 per token, plus a shared one | Qwen's config.json and the GGUF metadata |
| "Hinton called this dark knowledge" | in 2014 talks, before the 2015 paper | the 2014 lecture announcements |
| `nix-shell` "reproduces exactly" | follows the system channel; pinning nixpkgs would make it exact | `shell.nix` imports `<nixpkgs>` |
| "every example compares GPU against CPU", "every benchmark against PyTorch" | the ones that do, named | the code of each script |
| lesson 4's small-problem timings (0.075, 0.11 ms) | 0.063 and 0.094 ms, plus the fused rows | measured |
| lesson 10: "96 dependency levels" | 97 levels, 96 barriers | the plan, recomputed |
| lesson 13: Qwen4-35B-A3B "has a different tokenizer" | same vocabulary; its architecture isn't in llama.cpp b9190 | Qwen4's tokenizer README; every regular token has the same id; no `qwen4_moe` in the library |
| lesson 13: llama.cpp's tools can't return distributions | `llama-perplexity --kl-divergence-base` can, for whole chunks | llama.cpp's perplexity README |
| lesson 13: optimizer steps "of 16,384 answer tokens" | at least 16,384 (18,600 on average) | `distill.py`; 1,267,775 tokens over 68 steps |
| lesson 11 and a comment: the first block kernel "~0.8 ms" | removed (no longer measurable) | the kernel no longer exists |
| GRPO's default β = 0.05 | 0.2 | the β sweep: at 0.05 the model still collapses into "the the the" |

## The record

### Book, part I: learning is optimization

| claim | check 1 | check 2 |
|---|---|---|
| the learned b is 0.4988, the teacher's 0.5 | Lean prints `learned b 0.498750` | Python prints the same, on both backends |
| lr = 4 for the perceptron; Adam at 3·10⁻³ for the transformer | `Examples/Perceptron.lean` | `examples/transformer.py` defaults |
| the tape listing (nodes %0 to %11) | `lake exe perceptron` prints it | the plan's buffer numbering matches |
| the VJP table | `Autodiff.lean` and `autodiff.py` | every op passes the gradient check |
| X's gradient is never built | the plan has no such buffer | `needs` in `Autodiff.lean` |
| float32 keeps about 7 digits, float64 about 16 | IEEE 754: 24 and 53 significant bits | Goldberg, 1991 |
| exp(90) overflows float32 | e^88.7 ≈ 3.4·10³⁸, float32's maximum | IEEE 754 |
| softmax and cross-entropy subtract the row's maximum | `softmax.comp`, `cross_entropy.comp` | the CPU reference does the same |
| gradient checks agree to 10⁻¹² to 10⁻¹⁰ | perceptron 5.6·10⁻¹², causal softmax 9.2·10⁻¹² | transformer 8.3·10⁻¹¹ |
| our GPU sums run in a fixed order | no atomics in any kernel | a full transformer step is bit-identical over three runs |

### Book, part II: computers that do many things at once

| claim | check 1 | check 2 |
|---|---|---|
| 40 CUs, up to 2.9 GHz | AMD's specification page | TechPowerUp's listing (via search): 40 CUs, 2,560 shaders |
| 256-bit LPDDR5X-8000, 256 GB/s on paper | AMD's specification page | Chips and Cheese, 2025 |
| about 200 GB/s in practice | the fused perceptron: 206 GB/s | `torch.compile`: 208 GB/s |
| caches up to tens of MB (Strix Halo: a 32 MB Infinity Cache) | Chips and Cheese, two 2025 articles | none (one publisher; the book's wording stays within it) |
| 64 KB of shared memory per workgroup | `vulkaninfo`: 65536 | the course's kernels use at most that |
| subgroups of 64 on this GPU | `vulkaninfo`: subgroupSize 64 (32 to 64) | the benchmarks print "subgroups of 64" |
| a memory type that is device-local, host-visible and coherent | `vulkaninfo`: flags 0x7 | `allocate_buffer` finds it |
| cooperative matrices exist in Vulkan here | `vulkaninfo`: VK_KHR_cooperative_matrix | Khronos's extension page |
| 8 bindings, 16 bytes of push constants | `MAX_BINDINGS 8` in `tape_vk.c` | `common.glsl`'s push block |
| barriers only where needed: 18 dispatches, 8 barriers | the planner's levels (9) | the benchmark prints "18 dispatches, 8 barriers" |
| fused: 7 dispatches, 4 barriers, 11 nodes in registers | `lake exe perceptron` prints it | the benchmark prints it |
| perceptron table (6.66, 5.17, 5.60, 2.61 ms) | the benchmark's output | GB/s recomputed from ms and 512 MiB |
| interpreter 141 GB/s, specialized 154 GB/s | the saved benchmark logs (3.80, 3.48 ms) | 512 MiB divided by each time |
| 654 compare instructions in the interpreter | counted in the saved dump | the dump's 10 register spills match "scalar registers spilled" |
| launch sweep (2.69 ms at 448 to 512, 3.27 at 1,024) | `bench/fusion_slots.py` output | the kernel's 60 registers per lane cap residency below 1,024 subgroups |
| tiled GEMM: 64 × 64 tiles, slices of 16, 256 threads | `gemm.comp` | the lesson's arithmetic (64 and 4 reuses) |
| GEMM table | three runs of `bench/gemm.py`, medians | the run-to-run spread is reported |

### Book, part III: language models

| claim | check 1 | check 2 |
|---|---|---|
| Qwen's vocabulary: 248,320 | the student's config.json | the teacher's config and GGUF metadata |
| Qwen3.5-0.8B: d = 1,024; 24 layers, three linear-attention layers per attention layer | config.json | the model card's architecture list |
| uniform guessing costs ln 155 = 5.04 nats | arithmetic | `examples/transformer.py` prints 5.043 |
| the tiny model: d = 64, 4 heads, 2 blocks, 101,760 parameters | `transformer.py` | the parameter count recomputed from the shapes |
| pre-norm blocks, SwiGLU, RoPE as described | `transformer.py` | the CPU reference and gradient check |
| 2N FLOPs per token forward, 6N training | Kaplan et al., 2020 | the VJP count: two products per forward product |
| 8k positions × 248k vocabulary = 8 GB in fp32 | 8,192 × 248,320 × 4 bytes | `distill.py`'s comment: 1,024 positions = 1 GB |
| activation checkpointing costs about 30% more compute | Chen et al., 2016: one extra forward | forward 1 + backward 2, plus 1 |
| decoding table (1,049 vs 6,897 tokens/s) | four runs of `generate.py`, medians | the per-token breakdown from `bench/decode.py` |
| one block op by op takes about 50 dispatches | planned: 52 | the fused version: one |
| Q4_K: 4.5 bits per weight | ggml's `block_q4_K` size | Hugging Face's GGUF table |
| 256 experts, 8 per token | Qwen's config.json | the GGUF metadata |
| GRPO uses the group as the baseline | Shao et al., 2024 | `grpo.py` |
| distillation results | the run's log | the held-out evaluation in the same log |

### Book, part IV: the tools around the work

| claim | check 1 | check 2 |
|---|---|---|
| `module` + `public section`: names are private by default | the Lean Language Reference | the library's modules use it, and build |
| `Trace := StateT Tape (Except String)` | `Tape.lean` | it builds |
| uv's downloaded Pythons don't run on NixOS | NixOS Wiki | nixpkgs' uv documentation |
| PyTorch from pytorch.org's ROCm index | `pyproject.toml` | pytorch.org's install page |
| Lean and Python print identical numbers | the perceptron in Lean and in Python | both print loss 1.55·10⁻⁷, b 0.498750, max error 3.00·10⁻³ |

### The course

| lesson | claim | check 1 | check 2 |
|---|---|---|---|
| 3 | the optimal h is about ε^(1/3) ≈ 5·10⁻⁶ | arithmetic | the measured agreement at h = 10⁻⁵ |
| 3 | tolerances: 10⁻⁵ in tests, 10⁻⁴ in the benchmark | `test_engine.py` | `bench/perceptron.py` |
| 4 | the runtime's functions named in the table | `tape_vk.c` | they run in every program the checks execute |
| 5 | `sum` uses one workgroup of 256 | `sum.comp` | the plan dispatches one group |
| 5 | subgroups of 64 here, 8 on llvmpipe | `vulkaninfo` for both devices | the tests run on both |
| 6 | 22 buffers, 18 dispatches, 8 barriers | `lake exe perceptron --fuse=off` | the levels recomputed |
| 7 | five warm-up steps | `bench/perceptron.py` | none |
| 8 | the row program | printed by `lake exe perceptron` | the fused kernel's results match the CPU |
| 9 | each matmul's VJPs are the other two | re-derived | the gradient checks |
| 10 | 338 nodes, 296 dispatches, 97 levels | the plan | the run prints 96 barriers |
| 11 | five dispatches per token | `infer.py` | none |
| 12 | groups with equal rewards are skipped; temperature 1 | `grpo.py` | none |
| 13 | 1.27M answer tokens of 1.89M | the data files | the distillation log |
| 13 | all 248,077 student tokens match the teacher's | `teacher.py`'s log | the two configs' vocabularies |
| 13 | hub kernels are on by default | the installed transformers: `USE_HUB_KERNELS` defaults to "YES" | the training log shows no fallback |
| 13 | Qwen3.8-Flash-Next's architecture is missing from llama.cpp | Hugging Face GGUF notes | no `qwen4_exp` in this llama.cpp |
| 13 | PolyStrata's ROCm and log-probability details | PolyStrata's `STRIX_HALO.md` and `DETAILS.md` | its README |

### Code comments

| claim | check 1 | check 2 |
|---|---|---|
| X is 512 MiB | 131,072 × 1,024 × 4 bytes | the benchmark's header |
| 448 to 512 subgroups give 2.69 ms | `bench/fusion_slots.py` | the sweep in lesson 8 |
| a 1,024-position logits chunk is 1 GB | 1,024 × 248,320 × 4 bytes | none |
| no atomics in the kernels | the three mentions are comments saying so | the determinism run |
