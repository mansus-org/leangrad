# python/llm/: training real language models (chapters 24 to 26)

## Distilling and fine-tuning (chapter 24)

Teach Qwen3.5-0.8B-Base (the student) to imitate Qwen3.6-35B-A3B (the teacher)
by matching the teacher's next-token distributions on 4,000 chat examples.
This is the real-scale counterpart of chapters 20 to 23: PyTorch and
transformers train the student, and llama.cpp runs the 4-bit teacher.
Chapter 24 ([../../docs/24-distilling-a-real-model.md](../../docs/24-distilling-a-real-model.md))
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

## Rewards and decisions (chapters 25 and 26)

Both start from Qwen2.5-0.5B-Instruct, need no teacher, and are independent of
the steps above.

| command | what | produces | time |
|---|---|---|---|
| `uv run --group llm llm/rlvr.py` | GRPO on GSM8K: a program checks the final number ([chapter 25](../../docs/25-verifiable-rewards.md)) | `work/rlvr/` | over an hour |
| `uv run --group llm llm/system_one.py` | probabilities for the options of a closed question, in one pass ([chapter 26](../../docs/26-a-system-one-model.md)) | `work/system_one/` | ~25 min |

`scoring.py` holds the arithmetic of both (rewards, advantages, calibration
error, temperature) in numpy, tested by `../tests/test_scoring.py`.

## Downloads and outputs

Chapter 24 downloads about 25 GB into `~/.cache/huggingface` (the teacher GGUF is 22
GB). Outputs go to `work/` (a few GB, safe to delete). transformers fetches
Hugging Face's Triton kernels for Qwen3.5's linear-attention layers on first
use; `USE_HUB_KERNELS=NO` turns that off (about 3× slower training).
