# python/llm/: training real language models (chapters 25 to 30)

## Distilling and fine-tuning (chapter 26)

Teach Qwen3.5-0.8B-Base (the student) to imitate Qwen3.6-35B-A3B (the teacher)
by matching the teacher's next-token distributions on 4,000 chat examples.
This is the real-scale counterpart of chapters 20 to 22: PyTorch and
transformers train the student, and llama.cpp runs the 4-bit teacher.
Chapter 26 ([../../docs/26-distilling-a-real-model.md](../../docs/26-distilling-a-real-model.md))
explains every technique used here.

Run in order, inside `nix-shell`, from `python/`:

| step | command | produces | time |
|---|---|---|---|
| data | `uv run --group llm llm/data.py` | `work/data/{train,val}.npz`: tokenized chats | ~1 min |
| teacher | `uv run --group llm llm/teacher.py` | `work/teacher/{train,val}.npz`: the teacher's top-32 log-probabilities at every answer position | ~1 h |
| train | `uv run --group llm llm/distill.py` | `work/student/`: the fine-tuned student | ~35 min |
| plain fine-tuning (optional) | `uv run --group llm llm/distill.py --kl 0 --ce 1 --out sft` | `work/sft/`: the same student trained on the answers alone, to compare | ~35 min |
| compare | `uv run --group llm llm/chat.py ["a question"]` | answers before and after, side by side | ~1 min |

| file | what |
|---|---|
| `common.py` | model names, paths, and the two file formats (`Sequences`, `TopK`) |
| `data.py` | downloads one shard of ultrachat_200k, applies the chat template, tokenizes |
| `teacher.c` | ~150 lines of C on llama.cpp's `llama.h`: run a text, return top-k log-probabilities per position |
| `teacher.py` | builds `teacher.c` (with the Nix shell's llama.cpp), checks the vocabularies match, runs it |
| `distill.py` | the fine-tuning loop: KL loss on top-k + tail (or plain cross-entropy), AdamW, warmup + cosine, bf16, length bucketing, gradient accumulation, clipping, activation checkpointing, chunked LM head |
| `chat.py` | greedy answers from the student before and after each kind of training |

## Rewards, self-distillation and decisions (chapters 27 to 29)

All start from Qwen2.5-0.5B-Instruct, need no teacher, and are independent of
the steps above.

| command | what | produces | time |
|---|---|---|---|
| `uv run --group llm llm/rlvr.py` | GRPO on GSM8K: a program checks the final number ([chapter 27](../../docs/27-reinforcement-learning.md)) | `work/rlvr/` | over an hour |
| `uv run --group llm llm/rlvr_code.py` | GRPO on MBPP: unit tests, run in a sandbox, check Python functions; dynamic sampling and clipped reuse of each batch ([chapter 27](../../docs/27-reinforcement-learning.md)) | `work/rlvr_code/` | ~1 h 45 min |
| `uv run --group llm llm/self_distill.py` | the model writes, the tests filter, the model fine-tunes on what passed ([chapter 28](../../docs/28-self-distillation.md)) | `work/self_distill/` | |
| `uv run --group llm llm/system_one.py` | probabilities for the options of a closed question, in one pass ([chapter 29](../../docs/29-a-system-one-model.md)) | `work/system_one/` | ~25 min |

`scoring.py` holds the arithmetic of all of them (rewards, advantages, pass@k,
calibration error, temperature) in numpy, tested by `../tests/test_scoring.py`.
`judge.py` runs model-written code against unit tests inside bubblewrap (from
the Nix shell), tested by `../tests/test_judge.py`.

## Data, LoRA and quantization (chapters 25 and 30)

| command | what | produces | time |
|---|---|---|---|
| `uv run --group llm llm/clean.py` | rules, near-duplicates and leaked test questions in the chats, with examples of each ([chapter 25](../../docs/25-data.md)) | a report | ~1 min |
| `uv run --group llm llm/system_one.py --lora 16 --lr 2e-4 --out system_one_lora` | chapter 29's training with LoRA ([chapter 30](../../docs/30-lora-and-quantization.md)) | `work/system_one_lora/` | ~20 min |
| `uv run --group llm llm/quantize.py` | the fine-tuned model with 8 to 2 bits per weight, scored on chapter 29's test decisions | a table | |

`lora.py` holds the LoRA layer (`LoRA`, `add`, `merge`).

## Downloads and outputs

Chapter 26 downloads about 25 GB into `~/.cache/huggingface` (the teacher GGUF is 22
GB). Outputs go to `work/` (a few GB, safe to delete). transformers fetches
Hugging Face's Triton kernels for Qwen3.5's linear-attention layers on first
use; `USE_HUB_KERNELS=NO` turns that off (about 3× slower training).
