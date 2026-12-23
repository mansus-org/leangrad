# 13. Distilling a 35B model into a 0.8B one

**Read:** `python/llm/` in pipeline order: `common.py`, `data.py`, `teacher.c`
+ `teacher.py`, `distill.py`, `chat.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/data.py       # 4,000 chats → tokens              (~1 min)
    uv run --group llm llm/teacher.py    # teacher top-32 at every position  (~1 h)
    uv run --group llm llm/distill.py    # fine-tune the student             (~35 min)
    uv run --group llm llm/chat.py       # answers before vs after

Lessons 1 to 8 built the machinery under a training framework. This one uses
a real framework (PyTorch + transformers) on a real model, and spells out
every technique a modern fine-tuning run uses.

## The models, and why these two

- **Teacher: Qwen3.6-35B-A3B**, as Unsloth's 4-bit GGUF
  (`unsloth/Qwen3.6-35B-A3B-GGUF`, `UD-Q4_K_M`, 22 GB), one of the sizes
  PolyStrata offers for it. It is a mixture of experts: each of its 40 layers
  has 256 experts, a router picks 8 of them per token (plus a shared one),
  and so each token uses about 3B of the 35B weights. Run
  by **llama.cpp**, the reference GGUF runtime (from nixpkgs, Vulkan backend).
- **Student: Qwen3.5-0.8B-Base**, the smallest Qwen3.5, as pretrained, with
  no chat tuning. Before distillation it continues text; it doesn't answer.

**Logit distillation needs a shared vocabulary**: the teacher's probability
for token 51,234 means nothing to a student whose token 51,234 is a different
string. Qwen3.5 and 3.6 share one tokenizer (248,320 entries). `teacher.py`
checks every token's text against the GGUF before doing any work (all 248,077
real tokens match).

What was ruled out, and why:

- **Qwen3.8-Flash-Next**, the first model PolyStrata lists. Its architecture
  (`qwen4_exp`) isn't in mainline llama.cpp, nor in nixpkgs' b9190 used here.
  PolyStrata runs it on its own engine, which on Linux it compiles for this
  GPU against AMD's pre-release gfx1151 ROCm wheels. Its API returns up to 20
  log-probabilities per token, for the tokens it generates; distillation needs
  the distribution at every position of a given text.
- **Qwen4-35B-A3B** keeps Qwen3.5's vocabulary (its tokenizer README says so,
  and every regular token has the same id), but its architecture
  (`qwen4_moe`) isn't in llama.cpp b9190 either, so its GGUF doesn't load.
- The student: a "1B" model was asked for. Qwen3.5-0.8B is the smallest
  Qwen3.5 and shares the teacher's tokenizer.

## Step 1: data (`data.py`)

4,000 single-turn chats from `HuggingFaceH4/ultrachat_200k` (MIT). Each
becomes one token sequence through the **chat template**, the model family's
fixed text format for conversations:

    <|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>

`<|im_start|>` and `<|im_end|>` are single special tokens. The empty `<think>`
block is how Qwen asks for an answer without visible reasoning. The answer
ends in `<|im_end|>`, so the student learns when to stop. `first` marks the
first answer token. Loss and teacher logits cover only answers: 1.27M of the
1.89M tokens.

## Step 2: the teacher's logits (`teacher.c`, `teacher.py`)

llama.cpp's command-line tools generate text or score it. The nearest to
what we need, `llama-perplexity --kl-divergence-base`, saves every position's
distribution over fixed-size chunks of a text file, to compare two
quantizations of a model; it doesn't pick out answer positions or keep a top
k. Its C API gives exactly what we need: `teacher.c` loads the model
(every layer on the GPU), runs each sequence in one `llama_decode` with an
output requested at each answer position, and gets one row of 248,320 logits
per position. Each row is reduced on the CPU (OpenMP, AVX2) to:

- the **top 32 token ids and their log-probabilities** (log-softmax over the
  full vocabulary), and
- the log-probability of the token that actually comes next (to measure the
  teacher's own cross-entropy).

Why top 32: the full distribution is 1 MB per position, so 1.3 TB for this
data. The top 32 hold 99.1% of the teacher's probability on average (18% at
the least certain position), at 256 bytes per position (330 MB total). The
missing mass is kept as one "tail" bin (step 3).

Speed: 547 tokens/s over the 4,000 training chats. The teacher's own
cross-entropy on the answers is 1.06 nats per token. llama.cpp's own
`llama-bench` prompt speed for this model is 700 to 780 tokens/s, with logits
for the last position only. The gap
is the 248k-wide output layer at every position and moving 1 MB of logits per
token. Prompt processing for a 3B-active MoE is compute-bound, so this is the
GPU's ceiling, not ours.

## Step 3: the loss

For each answer position, the teacher gives q over its top-k tokens K. Let
q_tail = 1 − Σq_k. The student gives p over the whole vocabulary, and
p_tail = 1 − Σ_{k∈K} p_k. The loss is the KL divergence between the two
distributions coarse-grained to k + 1 bins:

    KL = Σ_{k∈K} q_k (log q_k − log p_k)  +  q_tail (log q_tail − log p_tail)

It is a proper KL (zero only when the student matches the teacher on every
bin), and the tail term keeps the student from piling probability onto tokens
outside the teacher's top 32. Compared with plain fine-tuning on the answer
text (cross-entropy against one-hot targets), each position teaches a whole
distribution: which wrong answers are nearly right, and how sure to be. That
is what Hinton called "dark knowledge" (talks in 2014; Hinton et al., 2015). `--ce` mixes in plain
cross-entropy if you want both.

## Step 4: the training loop (`distill.py`)

Each technique sits where it happens in the code:

- **Mixed precision.** Matmuls in bf16 under `torch.autocast`; weights,
  gradients and AdamW state in fp32. bf16 keeps fp32's exponent range, so no
  loss scaling is needed (fp16 needs it).
- **AdamW, warmup + cosine.** Decoupled weight decay on matrices only (not
  norm gains or biases); the learning rate climbs linearly for 5% of steps,
  then decays by a cosine to 10%.
- **Length bucketing.** Sequences sorted by length inside random blocks of 64,
  then packed into micro-batches of at most 8,192 tokens including padding.
  Padding is on the right, so a causal model's real tokens never attend to
  it, and no attention mask is needed.
- **Token-weighted gradient accumulation.** Micro-batches accumulate into
  optimizer steps of at least 16,384 answer tokens (18,600 on average here). Each micro-batch's loss sum is
  divided by its *step's* token count, so every token weighs the same
  whatever micro-batch it landed in. Dividing by each micro-batch's own count
  is a common, subtle bug.
- **Gradient clipping** to a global norm of 1.
- **Activation checkpointing** in the transformer: layer inputs are kept,
  everything else is recomputed in the backward pass. That trades about 30%
  more compute for a fraction of the activation memory (lesson 2's cost
  model).
- **Chunked LM head + loss.** Logits for 8k positions × 248k vocabulary would
  be 8 GB in fp32. The head and loss run on 1,024 positions at a time under
  `torch.utils.checkpoint`, so each chunk's logits are recomputed in the
  backward pass instead of stored. This is lesson 8 at LLM scale: don't keep
  in memory what you can recompute cheaply. (Liger Kernel's fused linear
  cross-entropy is the production version.)

Linear-attention note: Qwen3.5 interleaves Gated DeltaNet layers (a linear,
recurrent attention) with ordinary attention, 3 to 1. Their fast kernels are
Triton code that transformers 5 downloads from Hugging Face's
`kernels-community` organization on first use (`USE_HUB_KERNELS`, on by
default). With them, the full run below trained at 1,240 tokens/s (a shorter
test reached 1,470). With `USE_HUB_KERNELS=NO`, transformers uses its
reference PyTorch implementation: 485 tokens/s in that test, same results. The first step after a fresh install spends a few
minutes compiling the Triton kernels.

## Results

`uv run --group llm llm/distill.py`: one epoch over the 4,000 training chats
(1.27 million answer tokens) in 68 steps of about 18,600 tokens each, 33
minutes at 1,240 tokens/s.

| held-out chats, nats per answer token | KL to the teacher | cross-entropy |
|---|---:|---:|
| student before | 0.543 | 1.385 |
| student after | 0.503 | 1.343 |
| the teacher itself | | 1.032 |

The student moved 7% closer to the teacher, and its cross-entropy on the
real answers fell 3%: it closed 12% of the gap to the teacher's 1.03. One
epoch of 68 small steps at a learning rate of 3·10⁻⁵ is a gentle nudge.

The answers (`llm/chat.py`, greedy decoding) show what a nudge does and
doesn't do:

- **Pros and cons of working from home:** both fine. After, the answer opens
  with a framing sentence and uses headings: the teacher's style.
- **Why the sky is blue:** both partly wrong. After is shorter (two sentences
  where three were asked for) and adds a new mistake: the air "acts like a
  natural prism".
- **A palindrome function:** before is correct. After is wrong: it rejects
  any string containing one of the characters `[:space:]`, then walks into a
  check on odd lengths.

So the average got better and one sample got worse, and both are true.
Held-out loss measures many small shifts in probability; greedy decoding turns
small shifts into different answers; three answers are anecdotes, not a
measurement. To improve answers for real, the next steps are more data and
epochs, a learning-rate sweep, and an evaluation that runs the code the model
writes, on hundreds of tasks.

## Exercises

1. **SFT vs distillation.** Run `distill.py --ce 1` with the KL term
   disabled (add a `--kl` weight). Compare held-out KL and CE, and the
   answers. Where does plain fine-tuning fall short?
2. **Temperature.** Hinton's distillation softens both distributions with a
   temperature T > 1 (and scales the loss by T²). Implement it for the top-k
   + tail loss. What's the right way to re-temper a truncated distribution?
3. **More of the teacher.** k = 8, 32, 128: how much teacher mass and
   held-out KL does each buy, against disk and time?
4. **On-policy distillation.** Let the student generate answers and score
   them with the teacher (`teacher.c` already returns everything needed).
   Training on its own outputs fixes the mismatch between what the student
   sees in training (teacher-forced text) and at inference (its own text).
5. **LoRA.** Freeze the model, train rank-16 adapters on the attention and
   MLP projections. Compare memory, speed, and held-out KL.
6. **Your own kernels.** Replace the chunked head + loss with a custom
   `torch.autograd.Function` that computes the gradient with respect to the
   hidden states in its forward pass (the Liger approach). Measure peak memory
   with `torch.cuda.max_memory_allocated`.
