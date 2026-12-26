# Checking this book

The factual claims in this book and in the code's comments were checked twice
in December 2026, with a different kind of evidence each time, chosen by the
kind of claim:

- Claims about the code were read in the code, then confirmed by running it
  (printed plans, counts, results).
- Measured numbers were compared with the raw output of the run that produced
  them, then recomputed from that output or measured again. Where repeated
  runs differ, the text gives the median and the spread.
- Facts about hardware, models and tools came from the vendor's or project's
  own documentation, then from a second source: the GPU driver
  (`vulkaninfo`), a model's configuration file, a file's own metadata, the
  installed library's source, or an independent measurement.
- Statements from the literature were checked against the original paper.
  Every arXiv and DOI reference was resolved through the arXiv API (106
  papers) or Crossref (29 DOIs) and its title compared; every web page was
  checked by its title.
- The programs you type (`python/mine/`) were run when the chapter was
  written, then copied back out of the finished text and run again.
  `python/tests/test_programs.py` now does that for every run the book
  prints, and they print what the book prints, up to rounding in the last
  digits. It skips the runs that need the GPU, the timings of `speed.py` and
  `stride.py` (they vary as chapter 14 describes), and three whose numbers
  move with the CPU's rounding: the smallest steps of `mycheck.py` and the
  training runs of `copycat.py` and `adam.py`.
- The answers to the warm-ups (`docs/answers.md`) were worked out by hand,
  then compared with the interpreter sessions printed next to them, which
  `python/tests/test_answers.py` runs. An answer in words has no such check.

Textbook mathematics (definitions, the chain rule, Brent's bound, Amdahl's law)
is the exception. I derived it or computed examples of it, and the books and
papers under *Further reading* cover it, but I didn't look up every such
sentence in them.

A few facts are a single constant or name read straight from the code, with
no run that shows them; those rows say so ("none" in the check 2 column). One
hardware fact had a single publisher; its row says so too.

I made my own measurements on one machine: an AMD Ryzen AI Max+ 395 with its
Radeon 8060S, running Mesa 26.1.8 (RADV), PyTorch 2.15 for ROCm 10.0 and
llama.cpp b9190.

Part IV was reorganized later in December 2026: chapters 25 and 28 became
chapter 27, and chapters 28 and 31 are new. The training runs of the new
material (`rlvr_code.py`, `self_distill.py`) ran on the same machine, and their
numbers were copied from the logs in `python/llm/results/`. The new programs
you type (`gate.py`, `baseline.py`, `preferences.py`, `checker.py`, `tests.py`,
`selftrain.py`) ran on an Intel N100. They use numpy and public data sets, so
their output doesn't depend on the machine, with one exception that the text
points out: whether `tests.py` accepts MBPP's task 123 depends on how fast the
machine is. The references of the new chapters were resolved through the arXiv API (54 papers)
and Crossref (4 DOIs); each number quoted from a paper was checked in its
abstract and, where the abstract doesn't give it, in the paper's text.

Also late in December 2026, the programs of chapters 1, 2, 3, 10, 17, 18, 22
and 24 that ran on made-up data were changed to run on real data: the truth
table of a one-bit adder's carry, NOAA's Mauna Loa CO2 record, UCI's Skin
Segmentation pixels, the Collatz sequence, R's Old Faithful waiting times, and
*A Tale of Two Cities* from Project Gutenberg. They ran on the same Intel N100
as Part IV's new programs (numpy only, so the output doesn't depend on the
machine beyond rounding), and `python/tests/test_programs.py` replays them all
from the text.

## Claims the checks changed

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
| chapter 11's small-problem timings (0.075, 0.11 ms) | 0.063 and 0.094 ms, plus the fused rows | measured |
| chapter 20: "96 dependency levels" | 97 levels, 96 barriers | the plan, recomputed |
| chapter 26: Qwen4-35B-A3B "has a different tokenizer" | same vocabulary; its architecture isn't in llama.cpp b9190 | Qwen4's tokenizer README; every regular token has the same id; no `qwen4_moe` in the library |
| chapter 26: llama.cpp's tools can't return distributions | `llama-perplexity --kl-divergence-base` can, for whole chunks | llama.cpp's perplexity README |
| chapter 26: optimizer steps "of 16,384 answer tokens" | at least 16,384 (18,600 on average) | `distill.py`; 1,267,775 tokens over 68 steps |
| chapter 22 and a comment: the first block kernel "~0.8 ms" | removed (no longer measurable) | the kernel no longer exists |
| GRPO's default β = 0.05 | 0.2 | the β sweep: at 0.05 the model still collapses into "thethethe" |

## The record

### Part I: learning is optimization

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

### Part II: computers that do many things at once

| claim | check 1 | check 2 |
|---|---|---|
| 40 CUs, up to 2.9 GHz | AMD's specification page | TechPowerUp's listing (via search): 40 CUs, 2,560 shaders |
| 256-bit LPDDR5X-8000, 256 GB/s on paper | AMD's specification page | Chips and Cheese, 2025 |
| about 200 GB/s in practice | the fused perceptron: 206 GB/s | `torch.compile`: 208 GB/s |
| caches up to tens of MB (Strix Halo: a 32 MB Infinity Cache) | Chips and Cheese, two 2025 articles | none (one publisher; the book's wording stays within it) |
| 64 KB of shared memory per workgroup | `vulkaninfo`: 65536 | our kernels use at most that |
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
| tiled GEMM: 64 × 64 tiles, slices of 16, 256 threads | `gemm.comp` | chapter 16's arithmetic (64 and 4 reuses) |
| GEMM table | three runs of `bench/gemm.py`, medians | the run-to-run spread is reported |

### Part III: language models

| claim | check 1 | check 2 |
|---|---|---|
| Qwen's vocabulary: 248,320 | the student's config.json | the teacher's config and GGUF metadata |
| Qwen3.5-0.8B: d = 1,024; 24 layers, three linear-attention layers per attention layer | config.json | the model card's architecture list |
| uniform guessing costs ln 164 = 5.10 nats | arithmetic | `examples/transformer.py` prints 5.100 |
| the tiny model: d = 64, 4 heads, 2 blocks, 102,912 parameters | `transformer.py` | the parameter count recomputed from the shapes |
| pre-norm blocks, SwiGLU, RoPE as described | `transformer.py` | the CPU reference and gradient check |
| 2N FLOPs per token forward, 6N training | Kaplan et al., 2020 | the VJP count: two products per forward product |
| 8k positions × 248k vocabulary = 8 GB in fp32 | 8,192 × 248,320 × 4 bytes | `distill.py`'s comment: 1,024 positions = 1 GB |
| activation checkpointing costs about 30% more compute | Chen et al., 2016: one extra forward | forward 1 + backward 2, plus 1 |
| decoding table (987 vs 6,355 tokens/s) | four runs of `generate.py`, medians | the per-token breakdown from `bench/decode.py` |
| one block op by op takes about 50 dispatches | planned: 52 | the fused version: one |
| Q4_K: 4.5 bits per weight | ggml's `block_q4_K` size | Hugging Face's GGUF table |
| 256 experts, 8 per token | Qwen's config.json | the GGUF metadata |
| the tiny model's training table | `examples/transformer.py` on this book's text | a second run after small edits: validation losses within 0.05 |
| part of the validation gap is the kernels' language (final loss 2.68 → 2.43) | `examples/transformer.py` | the same script with every tenth block held out, run twice |
| distillation results | the run's log | the held-out evaluation in the same log |

### Part IV: post-training

| claim | check 1 | check 2 |
|---|---|---|
| the GRPO table (one run per β) | `examples/grpo.py` output | none |
| GRPO uses the group as the baseline | Shao et al., 2024 | `grpo.py` |
| MBPP: 974 problems, three asserts each; 374, 90, 500 and 10 | the data file: every problem has three | Hugging Face's split sizes |
| HH-RLHF helpful-base: 43,835 and 2,354 pairs | the data files, counted | `preferences.py` prints them |
| GSM8K's test set: 1,319 problems, the first answer 18 | the data file | the worked solution's `#### 18` |
| SMS Spam Collection: 5,574 messages, 747 spam, and its sources | the data file, counted | the collection's readme |
| `judge.py` stops the tricks of `tests.py`; MBPP's solutions pass 973 of 974 | `tests/test_judge.py` (11 tests) | `tests.py`; task 123 alone takes 4.9 s of 5 |
| `rlvr_code.py` results, pass@k, GSM8K, 1 h 43 min | the run's log | the 10-step averages add up to about 5,400 problems drawn |
| InstructGPT: 1.3B preferred to 175B; Zephyr above Llama2-Chat-70B; STaR and a model 30 times larger | the papers' abstracts | none |
| DAPO: clip 0.2 and 0.28, dynamic sampling, no KL; its reason for the higher ceiling | the paper's sections 2.3, 3.1, 3.2, 4.1 | the abstract names the four techniques |
| Llama 3: reward model, rejection sampling, SFT, DPO in six rounds; PPO tried | the paper's sections 1 and 4.1 | Figure 7's caption |
| Code Llama - Instruct: 62,000 questions, 52,000, ten solutions, about 14,000 kept | the paper's section 2.5 | none |
| Llama Guard's score is the probability of the first token | the paper's section 3.1 | the abstract: "binary decision scores" |
| DeepSeek-R1: 47.0 against 72.6 on AIME 2024; 800,000 samples; rule-based rewards | the paper's appendices F.1, B.3.3 and B.4.3, and section 2.2 | none |
| Askell et al. introduced "context distillation" | the paper's contributions list | Snell et al. cite it |
| Shao et al.: random rewards, +21.4 against +29.1 points | the abstract | none |

### Part V: the tools around the work

| claim | check 1 | check 2 |
|---|---|---|
| `module` + `public section`: names are private by default | the Lean Language Reference | the library's modules use it, and build |
| `Trace := StateT Tape (Except String)` | `Tape.lean` | it builds |
| uv's downloaded Pythons don't run on NixOS | NixOS Wiki | nixpkgs' uv documentation |
| PyTorch from pytorch.org's ROCm index | `pyproject.toml` | pytorch.org's install page |
| Lean and Python print identical numbers | the perceptron in Lean and in Python | both print loss 1.55·10⁻⁷, b 0.498750, max error 3.00·10⁻³ |

### The programs and the theory chapters

"Rerun" means the program was copied out of the finished text and printed the
same output again.

| chapter | claim | check 1 | check 2 |
|---|---|---|---|
| 1, 2, 4, 5, 6 | the outputs of `neuron.py`, `descend.py`, `mytape.py`, `mygrad.py`, `mycheck.py` | run | rerun |
| 3 | the worked products; the shape rule for Ā and B̄ | numpy | Ā = G·Bᵀ against finite differences |
| 7 | one neuron can't learn XOR, a hidden layer can | `xor.py`, both ways | rerun |
| 7, 12, 15 | the walkthrough: tanh on the CPU, on the GPU, then fused | done step by step in a copy of the repository | its tests: failing where the text says so, passing after |
| 8 | the envelope: 5.4 ms and 0.04 ms, 1.0 ms and 9.3 ms | arithmetic | recomputed by a second script |
| 9 | Amdahl: 5% sequential gives 13.6× on 40 units; Little: 100 KB in flight | arithmetic | recomputed by a second script |
| 9 | 18 launches in a chain of 9 | `span.py`, rerun | the planner's 8 barriers |
| 11 | the output of `byhand.py` | run | rerun |
| 14 | the GPU loses at 16 rows and wins by 9 to 12 times from 65,536 | `speed.py`, three runs | a fourth run: 0.04 ms against 0.02, then 10 and 13 times |
| 16 | 8.6 GB and 0.13 GB read; 2.9 and 0.47 ms | arithmetic | recomputed by a second script |
| 17 | entropy 1.040, cross-entropy 1.099, KL 0.059 nats | arithmetic | recomputed by a second script |
| 17 | the logits' gradient is p − onehot(y) | `counts.py`: equal to the tape's | finite differences |
| 18, 19, 20, 21 | the outputs of `bpe.py`, `attend.py`, `copycat.py`, `adam.py` | run | rerun |
| 22, 26 | the outputs of `cache.py`, `topk.py`, `soft.py` | run | rerun |
| 23 | the outputs of `cachesize.py`, `latent.py`, `indexer.py`, `compress.py`, `delta.py` | run | rerun |
| 24 | the outputs of `experts.py`, `hyper.py`, `draft.py` | run | rerun |
| 27 | the outputs of `gate.py`, `baseline.py`, `preferences.py`, `checker.py`, `tests.py` | run | rerun |
| 28, 29 | the outputs of `selftrain.py`, `decide.py` | run | rerun |
| 32 | `Simplify.lean` is proved correct | Lean accepts it | a deliberately broken pass is rejected |

### Details, by chapter

| chapter | claim | check 1 | check 2 |
|---|---|---|---|
| 1 | the carry is 1 when at least two of the three bits are 1 | the truth table in `neuron.py` | binary addition by hand: 1 + 1 + 0 = 10 |
| 1 | Mauna Loa 2019 to 2024: 72 months, 408.7 to 426.9 ppm; the seasonal part's variance 4.7 ppm², 0.26 left by a line | NOAA's data file, through `fit.py` | NOAA's seasonally adjusted column |
| 2 | Skin Segmentation: 245,057 pixels, 50,859 of them skin, from FERET and PAL face images; CC BY 4.0 | the data file, counted | the UCI repository's page |
| 2 | exact steps reach a loss of 0.0555 after 10,000 | `noise.py`'s gradient, run | none |
| 3 | the CO2 table's two terms: the yearly level, and the seasons (highest in May, lowest in September and October) | the singular vectors, printed | the monthly means of NOAA's seasonal part |
| 6 | the optimal h is about ε^(1/3) ≈ 5·10⁻⁶ | arithmetic | the measured agreement at h = 10⁻⁵ |
| 6 | tolerances: 10⁻⁵ in tests, 10⁻⁴ in the benchmark | `test_engine.py` | `bench/perceptron.py` |
| 10 | the outputs of `lockstep.py`; 128 KB of registers are 512 for each of 64 lanes | run; arithmetic | rerun |
| 10 | Collatz: 6, 7 and 27 take 8, 16 and 111 rounds | `lockstep.py`'s loop | a plain Python loop |
| 11 | the runtime's functions named in the table | `tape_vk.c` | they run in every program the checks execute |
| 12 | `sum` uses one workgroup of 256 | `sum.comp` | the plan dispatches one group |
| 12 | subgroups of 64 here, 8 on llvmpipe | `vulkaninfo` for both devices | the tests run on both |
| 12 | the outputs of `race.py`; the listings of `sum` and `matvec` | run; the shader files | rerun |
| 13 | 22 buffers, 18 dispatches, 8 barriers | `lake exe perceptron --fuse=off` | the levels recomputed |
| 13 | the outputs of `reuse.py`; the loss is on level 42 | run | the plan's levels, printed separately |
| 14 | five warm-up steps | `bench/perceptron.py` | none |
| 14 | the outputs of `noisy.py` | run | rerun |
| 15 | the row program | printed by `lake exe perceptron` | the fused kernel's results match the CPU |
| 16 | each matmul's VJPs are the other two | re-derived | the gradient checks |
| 16 | the outputs of `misses.py`; about 3.5 · n³/√M reads | run; arithmetic | the reads follow 2n³/t while three tiles fit |
| 17 | the outputs of `twokl.py` | run | rerun |
| 17 | Old Faithful: 272 waits, peaks near 54 and 80 minutes | the data file | R's documentation of `faithful` |
| 17, 18, 22, 24 | the opening sentence and the text of *A Tale of Two Cities* | Project Gutenberg's file | the sentence's familiar wording |
| 18 | the outputs of `vocab.py` (it reads chapters 1 to 4 and 9, so they move with the text) | run | rerun |
| 18 | Qwen's token table: 254M of 0.75B numbers | the model's config.json | the log's parameter count |
| 19 | the outputs of `scale.py` and `depth.py` | run | the variance of q·k is d: derived |
| 20 | 338 nodes, 296 dispatches, 97 levels | the plan | the run prints 96 barriers |
| 20 | 102,912 parameters, and the table of their parts | arithmetic from `shapes` | the run prints the total |
| 20 | an untrained model costs about ln 164 + ½ = 5.60 nats | the mean of e^z for normal z with variance 1 is e^½ | the measured loss at step 0, 5.597 |
| 20 | learning rates 0.0001, 0.0030, 0.0017, 0.0003 | the formula in `transformer.py` | recomputed by a script |
| 21 | the outputs of `smallfloats.py` and `parallel.py`; 1.5 gradients sent per GPU | run | 2(P − 1)/P, derived |
| 21 | Chinchilla: 70B parameters, 1.4T tokens | the paper | about 20 tokens per parameter: arithmetic |
| 22 | five dispatches per token | `infer.py` | none |
| 22 | 44 tokens/s; 0.8 s and 22.5 s for 1,000 tokens; 28 requests | arithmetic | recomputed by a script |
| 22 | "th" is followed by an e 64% of the time in the book | `topk.py` at temperature 1 | counted directly: 64.4% |
| 23 | cache sizes per token and layer: 2,048, 32,768 and 576 numbers | the models' config.json files | DeepSeek-V2's formula, d_c + d_r |
| 23 | V3.2 and V4 read 135M and 34M or 4M numbers per query at 1M tokens | arithmetic from the config files | DeepSeek-V4's PyTorch code (block sizes, index width, top k) |
| 23 | LSA: 16 + 1,024 + 1,008 tokens; 83%, 93%, 4.5%, and the timings | LongCat's paper | none: one team's measurements |
| 23 | V4 mixes 8 tokens per entry, a softmax per column, finished blocks only | DeepSeek-V4's paper | its PyTorch code |
| 24 | the bias changes who is chosen, not the weights | DeepSeek-V3's paper | DeepSeek-V4's PyTorch code |
| 24 | experts, streams and drafts of each model | config.json files | the papers and model pages |
| 24 | unconstrained streams reached a gain of about 3,000; mHC costs 6.7% | the mHC paper | none: one team's measurements |
| 24 | accept-or-redraw reproduces p exactly | the algebra in the text | `draft.py`, 100,000 tokens |
| 24 | acceptance 89.9%; the formula's 1.90, 3.43 and 4.67 tokens per run | computed from `draft.py`'s two tables | `draft.py` measures 1.90, 3.43 and 4.65 |
| 25 | what the cleaning removed: 60,000 chats to 57,644 | the run's log | the four counts add up |
| 26 | 1.27M answer tokens of 1.89M | the data files | the distillation log |
| 26 | the 23 tokens of "What is 2 + 2?", with the answer from 20 | `encode` in `data.py`, run | the positions `distill.py` selects |
| 26 | uniform guessing costs 12.42 nats; 1.385 nats is 25% | arithmetic | recomputed by a script |
| 26 | LIMA's 1,000 examples and 65B model; InstructGPT's order of training | the papers' abstracts | none |
| 26 | all 248,077 student tokens match the teacher's | `teacher.py`'s log | the two configs' vocabularies |
| 26 | hub kernels are on by default | the installed transformers: `USE_HUB_KERNELS` defaults to "YES" | the training log shows no fallback |
| 26 | Qwen3.8-Flash-Next's architecture is missing from llama.cpp | Hugging Face GGUF notes | no `qwen4_exp` in this llama.cpp |
| 26 | PolyStrata's ROCm and log-probability details | PolyStrata's `STRIX_HALO.md` and `DETAILS.md` | its README |
| 26 | plain fine-tuning: KL 0.543 to 0.609, cross-entropy 1.385 to 1.321 | the run's log | the starting values equal the distillation run's |
| 27 | groups with equal rewards are skipped; temperature 1 | `grpo.py` | none |
| 27 | the outputs of `gate.py`: learned within 0.002 of the formula | run | the formula, by hand for β = 0.2: odds 49 × e⁻⁵ |
| 27 | the outputs of `baseline.py`; 21 times the noise; the best baseline per row | run | answer P4, by hand |
| 27 | 7,473 training problems; advantages +1.73 and −0.58 | the data files; `advantages`, run | the standard deviation worked out by hand |
| 28 | the outputs of `selftrain.py`; 87.0% is the share of ordinary messages | run | 1 − 204/1,574 = 87.0% |
| 29 | what Jev returns, and what isn't published about it | TypeSafe's documentation | none |
| 29 | guessing: 61.3%, 15.0%, 59.5%, 12.5% | the test split, rebuilt from the seed | `unseen` has 8 options: 1/8 |
| 29 | accuracy, ECE and latency | the run's log | the saved model, scored again on the CPU in float32: accuracy within 0.2 points, ECE within 0.007 (`choice` and latency weren't repeated) |
| 30 | LoRA against full fine-tuning, two seeds | the runs' logs | none: two seeds only |

### Code comments

| claim | check 1 | check 2 |
|---|---|---|
| X is 512 MiB | 131,072 × 1,024 × 4 bytes | the benchmark's header |
| 448 to 512 subgroups give 2.69 ms | `bench/fusion_slots.py` | the sweep in chapter 15 |
| a 1,024-position logits chunk is 1 GB | 1,024 × 248,320 × 4 bytes | none |
| no atomics in the kernels | the three mentions are comments saying so | the determinism run |
