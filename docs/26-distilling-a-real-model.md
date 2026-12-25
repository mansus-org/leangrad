# 26. Fine-tuning and distilling a real model

**Read:** `python/llm/` in pipeline order: `common.py`, `data.py`, `teacher.c`
+ `teacher.py`, `distill.py`, `chat.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/data.py       # 4,000 chats → tokens              (~1 min)
    uv run --group llm llm/teacher.py    # teacher top-32 at every position  (~1 h)
    uv run --group llm llm/distill.py    # fine-tune the student             (~35 min)
    uv run --group llm llm/distill.py --kl 0 --ce 1 --out sft
                                         # the same, without the teacher   (~35 min)
    uv run --group llm llm/chat.py       # answers before vs after

Everything so far has been the machinery that a training framework normally
keeps out of sight. Here I use a framework at last (PyTorch and transformers)
to fine-tune a real model, a 0.8B Qwen taught by a 35B one, and the training
script spells out every technique a modern fine-tuning run uses.

## Two ways to teach with text

**Supervised fine-tuning** (**SFT**, which this chapter calls plain
fine-tuning) trains on examples of the behaviour you want, such as questions
with good answers, with the ordinary cross-entropy loss on the answer tokens.

In **distillation**, a big **teacher** model gives, at every position, its
whole probability distribution over the next token, and the small **student**
is trained to match it. These **soft targets** say more than one correct token
ever could: which wrong answers were nearly right, and how sure to be. Hinton
called this "dark knowledge", in 2014 talks that preceded the paper (Hinton,
Vinyals and Dean, 2015). The loss is the KL divergence of chapter 17, KL(teacher ‖
student) = Σ q (log q − log p), where q is the teacher's probability and p the
student's; it is zero when the two distributions match. Storing 248k
probabilities per position is impossible at scale, so I keep the teacher's top
32 tokens plus one "tail" bin for the rest.

<!-- figure: distill | The distillation pipeline. The teacher runs once over the training text and its top-32 log-probabilities are saved. Training then needs only the student and those files. -->

## Plain fine-tuning, step by step

Plain fine-tuning, the simpler of the two, is less new than it sounds. It is
chapter 20's training over again (predict the next token, take the
cross-entropy, follow the gradient), with three changes: the weights start
somewhere sensible, the text has a particular shape, and only some positions
count. The code is in `data.py` and `distill.py`, because distillation needs
the same pieces.

### It starts from a trained model

```python
model = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32)
```

This one line replaces `init`. Chapter 20's model began as random numbers,
with a loss worse than guessing, and guessing evenly over this model's 248,320
tokens would cost ln 248,320 = 12.42 nats. The student, before I have
fine-tuned it at all, is already at 1.385 nats on held-out answers (see
*Results*): on a geometric average, a probability of 25% for the right token.

The model already knows spelling, grammar and a good many facts. What this
**base model** lacks is a habit. It was trained to continue documents, and in
documents a question is often followed by another question, as on an exam
paper. Fine-tuning mostly teaches the habit of answering: after a question
comes an answer in the examples' tone, and after the answer comes a stop.

The trained start also sets the learning rate. It is 3·10⁻⁵, a hundred times
smaller than the tiny model's 3·10⁻³, because these weights are worth keeping
and big steps would trample them. And one pass over a few thousand examples
can be enough to change how such a model behaves, since a habit is a great
deal less to learn than a language. (The LIMA paper, Zhou et al., 2023, fine-tuned a
65B model on only 1,000 carefully chosen examples.)

### A conversation is one string

A language model has no idea who is talking; all it ever sees is tokens. The
**chat template**, the model family's fixed text format for conversations,
writes the roles into the text, and `encode` in `data.py` appends the answer:

```python
p = tok(prompt, add_special_tokens=False).input_ids
a = tok(answer + "<|im_end|>", add_special_tokens=False).input_ids
return p + a, len(p)
```

For the question "What is 2 + 2?" and the answer "4." this gives 23 tokens:

| positions | text | part |
|---|---|---|
| 0 to 12 | `<\|im_start\|>user\nWhat is 2 + 2?<\|im_end\|>\n` | the question |
| 13 to 19 | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` | "now answer" |
| 20, 21 | `4`, `.` | the answer |
| 22 | `<\|im_end\|>` | "I'm done" |

Leave out the last row and the model is never trained to produce `<|im_end|>`,
so it never learns to stop: it finishes its answer and carries on, often by
inventing the user's next question for them.

When you talk to the model later, use the same template. It learned to answer
after exactly this sequence of tokens, and any other format puts it in a
situation it never trained for.

### Only the answer counts

`encode` also returns `len(p)`, which is 20 here: the index of the first answer
token, called `first`. The training loop uses it to pick positions:

```python
positions.append(b * T + np.arange(f - 1, len(s) - 1))  # position p predicts token p + 1
```

| the model has read up to | it must predict | counted? |
|---|---|---|
| 5 | token 6, `2` | no: the user writes this |
| 18 | token 19, a blank line | no: the template writes this |
| 19 | token 20, `4` | yes |
| 20 | token 21, `.` | yes |
| 21 | token 22, `<\|im_end\|>` | yes |

This is the **loss mask**. The model still *reads* the question (attention needs
it to predict the answer), but it isn't graded on it: the point is a model that
answers questions, and writing them is the user's job. In my data 1,267,775 of
1,885,165 tokens count (about two in three).

Look at the first counted row. It is position 19, and not 20, because the
prediction for a token is made one position before it. Start at `first`
instead of `first - 1` and nothing raises an error. The loss looks plausible,
too, and all the while the model is never taught how to *begin* an answer.
Whenever you write a loss mask, I'd print a few rows of it, as I did here.

### The loss

```python
logits = (h @ head.T).float()
ls = logits.log_softmax(-1)
ce = -ls.gather(1, target[:, None])[:, 0]
```

Nothing here is new. `h` holds one row for each counted position, and the three
lines are chapter 18's scores, log-probabilities, and minus the log-probability
of the token that really comes next. Average over the counted tokens, call
`backward`, and the rest of the loop (Adam, warmup, clipping) is chapter 21's.

### Failure modes

- The model copies everything in the examples, including the parts you'd
  rather it didn't. Wordy answers make a wordy model, and confident mistakes
  teach it to make confident mistakes. Read a random sample of your data before
  you train on it; I know of no cheaper hour in the whole business.
- It overfits quickly: a large model can memorize a small data set in a few
  passes. Watch the loss on held-out chats, as in chapter 21.
- It forgets. The new examples pull on the same weights that hold everything
  else, and nothing in the loss protects what the examples don't mention. This
  is **catastrophic forgetting** (Kirkpatrick et al., 2017). A small learning
  rate, few passes and varied examples all help.
- A lower loss doesn't promise a better answer. The loss grades one token at a
  time, each after a *correct* beginning. In use, the model reads its own
  words, and an early mistake stays in the text for everything after it to
  build on. *Results* has an example.

### The limit of one right token

At each position plain fine-tuning says exactly one thing: *this* token was
right. Suppose the answer begins "Yes", where "Sure" would have done as well.
The target treats "Sure" exactly like nonsense (both get 0), and the gradient
on the scores shows how little else the method has to say:

| method | gradient on the scores | what it needs |
|---|---|---|
| plain fine-tuning (SFT) | p − onehot(the right token) | good answers |
| distillation | p − q, the teacher's whole distribution | good answers, and a teacher |
| reinforcement learning (chapter 27) | (p − onehot(the model's own token)) × how good the result was | a way to grade answers |

In practice the methods are combined: InstructGPT (Ouyang et al., 2022) was
fine-tuned on written answers first, and trained with reinforcement learning
after that.

`distill.py` runs the first two, and `--kl` and `--ce` are the weights of their
losses. The default (`--kl 1 --ce 0`) is distillation. With `--kl 0 --ce 1` it
is plain fine-tuning on the same chats in the same order, at the same learning
rate, which makes for a fair fight in *Results*.

## Build it: soft targets against samples

A made-up teacher with 50 tokens is enough to measure how much more a
distribution says than a single token. Save as `python/mine/soft.py`:

```python
import numpy as np

V, K = 50, 8
rng = np.random.default_rng(0)
teacher = 1 / np.arange(1, V + 1) ** 1.5         # a few likely tokens and a long tail
teacher /= teacher.sum()

def kl(q, p):
    return float((q * np.log(q / p)).sum())

# How many sampled answers is one row of teacher probabilities worth?
print("samples   KL(teacher || student)   (V-1)/(2n)")
for n in (100, 1000, 10000, 100000):
    trials = []
    for _ in range(200):
        counts = np.bincount(rng.choice(V, size=n, p=teacher), minlength=V)
        trials.append(kl(teacher, (counts + 0.5) / (n + 0.5 * V)))
    print(f"{n:7d}   {np.mean(trials):.5f}                  {(V - 1) / (2 * n):.5f}")

# The loss of distill.py: the teacher's top K tokens, and one bin for the rest.
def loss_and_grad(z):
    p = np.exp(z - z.max()); p /= p.sum()
    q, q_tail, p_tail = teacher[:K], 1 - teacher[:K].sum(), 1 - p[:K].sum()
    loss = (q * np.log(q / p[:K])).sum() + q_tail * np.log(q_tail / p_tail)
    target = np.concatenate([q, q_tail * p[K:] / p_tail])   # the tail, shared as the student does
    return loss, p - target

z = np.zeros(V)
for step in range(1001):
    loss, g = loss_and_grad(z)
    if step in (0, 10, 100, 1000):
        p = np.exp(z) / np.exp(z).sum()
        print(f"step {step:4d}  loss {loss:.6f}  true KL {kl(teacher, p):.6f}")
    z = z - 1.0 * g
eps = 1e-6                                       # check the gradient, as always (chapter 6)
z = rng.standard_normal(V)
numeric = [(loss_and_grad(z + eps * e)[0] - loss_and_grad(z - eps * e)[0]) / (2 * eps) for e in np.eye(V)]
print(f"gradient error {abs(loss_and_grad(z)[1] - numeric).max():.1e}")
```

```
$ uv run mine/soft.py
samples   KL(teacher || student)   (V-1)/(2n)
    100   0.12733                  0.24500
   1000   0.02242                  0.02450
  10000   0.00243                  0.00245
 100000   0.00024                  0.00024
step    0  loss 1.557321  true KL 1.607814
step   10  loss 0.333940  true KL 0.384433
step  100  loss 0.006996  true KL 0.057489
step 1000  loss 0.000000  true KL 0.050493
gradient error 4.1e-10
```

The first table estimates the teacher from sampled answers, which is all that
plain fine-tuning ever gets. The error falls as (V − 1)/(2n), so knowing this
one distribution to within 0.0025 nats takes 10,000 samples, where the
teacher's probabilities would have said the same in one row. Worse, in real
text every context is new, so plain fine-tuning sees each distribution through
a *single* sample: it has to judge how each die is weighted from one throw.

Below that, the program trains on the teacher's top 8 tokens plus one bin for
the rest, the scheme `distill.py` uses with the top 32. The loss reaches 0 and
the true KL doesn't. The missing 0.05 nats are the shape of the tail: the
student knows how much probability belongs to the 42 other tokens together
and, since nothing told it otherwise, shares it out evenly. That is the price
of storing less, and with a real teacher it is a small one, because there the
tail holds under 1% on average (step 2 below) and leaves little to get wrong.

## The teacher and the student

Distillation needs two models that agree about a great deal, starting with what
the tokens are. I chose a Qwen3.6 teacher and a Qwen3.5 student:

- **Teacher: Qwen3.6-35B-A3B**, as Unsloth's 4-bit GGUF
  (`unsloth/Qwen3.6-35B-A3B-GGUF`, `UD-Q4_K_M`, 22 GB), one of the sizes
  PolyStrata offers for it. It is a mixture of experts: each of its 40 layers
  has 256 experts, a router picks 8 of them per token (plus a shared one), and
  so each token uses about 3B of the 35B weights. I run it with
  **llama.cpp**, the reference GGUF runtime (from nixpkgs, Vulkan backend).
- **Student: Qwen3.5-0.8B-Base**, as pretrained, with no chat tuning: the
  base model of *It starts from a trained model*. A "1B" model was asked for,
  and 0.8B is the smallest Qwen3.5.

Logit distillation needs a shared vocabulary. The teacher's probability for
token 51,234 means nothing to a student whose token 51,234 is a different
string. Qwen3.5 and 3.6 share one tokenizer (248,320 entries), and `teacher.py`
trusts nobody: before it scores a single chat, it checks every token's text
against the GGUF (all 248,077 real tokens match).

Other candidates fell out along the way:

- **Qwen3.8-Flash-Next**, the first model PolyStrata lists. Its architecture
  (`qwen4_exp`) isn't in mainline llama.cpp, nor in nixpkgs' b9190 used here.
  PolyStrata runs it on its own engine, which on Linux it compiles for this
  GPU against AMD's pre-release gfx1151 ROCm wheels. Its API returns up to 20
  log-probabilities per token, for the tokens it generates; distillation needs
  the distribution at every position of a given text.
- **Qwen4-35B-A3B** keeps Qwen3.5's vocabulary (its tokenizer README says so,
  and every regular token has the same id), but its architecture
  (`qwen4_moe`) isn't in llama.cpp b9190 either, so its GGUF doesn't load.

## Step 1: data (`data.py`)

I take the first question and answer of 4,000 chats from
`HuggingFaceH4/ultrachat_200k` (MIT) for training, and of 200 more from its
test split for the held-out scores in *Results*. Each becomes one token
sequence through the chat template, as in *A conversation is one string*:

    <|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>

`<|im_start|>` and `<|im_end|>` are single special tokens. The empty `<think>`
block is how Qwen asks for an answer without visible reasoning. `data.py` skips
chats longer than 1,024 tokens and answers shorter than 16. The teacher's
logits, like the loss, cover only the answers: 1.27 million of the 1.89 million
tokens.

## Step 2: the teacher's logits (`teacher.c`, `teacher.py`)

llama.cpp's command-line tools generate text or score it, and neither is quite
what distillation wants. The nearest, `llama-perplexity --kl-divergence-base`,
saves every position's distribution over fixed-size chunks of a text file (it
exists to compare two quantizations of a model), but it doesn't pick out answer
positions or keep a top k. One level down, llama.cpp's C API gives exactly what
distillation needs. `teacher.c` loads the model (every layer on the GPU), runs
each sequence in one `llama_decode` with an output requested at each answer
position, and gets one row of 248,320 logits per position. Each row is reduced
on the CPU (OpenMP, AVX2) to:

- the top 32 token ids and their log-probabilities (log-softmax over the full
  vocabulary), and
- the log-probability of the token that actually comes next (to measure the
  teacher's own cross-entropy).

Keeping only the top 32 is a matter of disk space. The full distribution is
1 MB per position, which makes 1.3 TB for this data, and that is a lot of disk
to fill for one experiment. The top 32 hold 99.1% of the teacher's probability
on average (18% at the least certain position), at 256 bytes per position, or
330 MB in all. The missing mass is kept as one "tail" bin (step 3).

The teacher got through the 4,000 training chats at 547 tokens/s, and its own
cross-entropy on the answers is 1.06 nats per token. That speed is below the
700 to 780 tokens/s that llama.cpp's own `llama-bench` measures for prompts on
this model, because `llama-bench` computes logits for the last position only;
`teacher.c` pays for the 248k-wide output layer at every position, and moves
1 MB of logits per token. Prompt processing for a 3B-active MoE is
compute-bound, so what limits it is the GPU's compute rather than the code that
drives the GPU.

## Step 3: the loss

For each answer position, the teacher gives q over its top-k tokens K. Let
q_tail = 1 − Σq_k. The student gives p over the whole vocabulary, and
p_tail = 1 − Σ_{k∈K} p_k. The loss is the KL divergence between the two
distributions, each merged into k + 1 bins (the teacher's top k tokens, and
the tail):

    KL = Σ_{k∈K} q_k (log q_k − log p_k)  +  q_tail (log q_tail − log p_tail)

It is a proper KL (zero only when the student matches the teacher on every
bin), and the tail term keeps the student from piling probability onto tokens
outside the teacher's top 32. This is the loss that *Build it* tried with
k = 8; `token_losses` in `distill.py` computes it for each position.

## Step 4: the training loop (`distill.py`)

Chapter 21 explained the techniques below with this file in mind, so here I
only list what each one does in it. `distill.py` writes them all out in plain
PyTorch, at the point where they happen. A library's trainer would do the same
work out of view, which is convenient until you want to know what it did.

- Mixed precision: matmuls in bf16 under `torch.autocast`, with weights,
  gradients and AdamW state in float32. bf16 keeps float32's exponent range,
  so no loss scaling is needed (fp16 needs it).
- AdamW with warmup and a cosine schedule. Weight decay is decoupled and
  applies to matrices only (not norm gains or biases); the learning rate
  climbs linearly for 5% of steps, then decays by a cosine to 10%.
- Length bucketing (chapter 25). Sequences are sorted by length inside random
  blocks of 64, then grouped into micro-batches of at most 8,192 tokens
  including padding. Padding is on the right, so a causal model's real tokens
  never attend to it, and no attention mask is needed.
- Gradient accumulation weighted by tokens. Micro-batches accumulate into
  optimizer steps of at least 16,384 answer tokens (18,600 on average here).
  Each micro-batch's loss sum is divided by its *step's* token count, so every
  token weighs the same whatever micro-batch it landed in. Dividing by each
  micro-batch's own count is a common, subtle bug.
- Gradient clipping to a global norm of 1.
- Activation checkpointing in the transformer: layer inputs are kept, and
  everything else is recomputed in the backward pass, for about 30% more
  compute (chapter 5's cost model).
- A chunked LM head and loss. Logits for 8k positions × 248k vocabulary would
  be 8 GB in float32. The head and loss run on 1,024 positions at a time under
  `torch.utils.checkpoint`, so each chunk's logits are recomputed in the
  backward pass instead of stored, as in chapter 15. (Liger Kernel's fused
  linear cross-entropy is the production version.)

The speed also depends on a setting outside `distill.py`. Qwen3.5
interleaves Gated DeltaNet layers (a linear, recurrent attention) with ordinary
attention, 3 to 1, and the fast kernels for those layers are Triton code that
transformers 5 downloads from Hugging Face's `kernels-community` organization
on first use (`USE_HUB_KERNELS`, on by default). With them, the full run below
trained at 1,240 tokens/s, and a shorter test reached 1,470. With
`USE_HUB_KERNELS=NO`, transformers falls back on its reference PyTorch
implementation, and the same test ran at 485 tokens/s (about a third of the
speed) with the same results. Expect the first step after a fresh install to
spend a few minutes compiling the Triton kernels.

## Results

The distillation run, `uv run --group llm llm/distill.py`, made one epoch over
the 4,000 training chats (1.27 million answer tokens) in 68 steps of about
18,600 tokens each, and took 33 minutes at 1,240 tokens/s. The plain fine-tune
is the same command with `--kl 0 --ce 1`, and took the same 68 steps.

Both columns are losses on the 200 held-out chats, so lower is better. The KL
column is the one distillation tries to lower, the cross-entropy column the one
plain fine-tuning tries to lower, and bold marks the best student in each.

| held-out chats, nats per answer token | KL to the teacher | cross-entropy |
|---|---:|---:|
| student before | 0.543 | 1.385 |
| after distillation | **0.503** | 1.343 |
| after plain fine-tuning | 0.609 | **1.321** |
| the teacher itself | | 1.032 |

Distillation moved the student 7% closer to the teacher, and its cross-entropy
on the real answers fell 3%, which closes 12% of the gap to the teacher's 1.03.
That is modest, as it should be: one epoch of 68 small steps at a learning rate
of 3·10⁻⁵ is a gentle nudge.

Plain fine-tuning did better on the real answers (18% of the gap) and ended 12%
*further* from the teacher than it started. That looks perverse until you ask
who wrote the answers: another model, not the teacher. Plain fine-tuning pulls
the student toward that model and distillation pulls it toward the teacher, and
the two stand in different places.

Each method wins on the number it was trained to lower, so the table can't tell
you which student is better, and a report that some method "improves the loss"
says little until you know whose loss it was. There is also only one run of
each method here, on 4,000 chats.

`llm/chat.py` puts three questions to the student before training and after
each method (greedy decoding, cut off at 200 tokens):

- Asked for the pros and cons of working from home, all three versions of the
  student do fine. After distillation, the answer opens with a framing
  sentence and uses headings, which is the teacher's style; after plain
  fine-tuning, it is shorter and has no bold type.
- Asked why the sky is blue, in three sentences, all three are partly wrong.
  The distilled student writes two sentences and says the air acts "like a
  natural prism". After plain fine-tuning, it writes three paragraphs and
  blames "tiny water droplets".
- Asked for a palindrome function, the student before training writes one that
  works, except that it forgets the capital letters its own comment promises
  to ignore. The distilled student's version is wrong: it rejects any string
  containing one of the characters `[:space:]`, then walks into a check on odd
  lengths. After plain fine-tuning, it starts removing punctuation, one line
  per character, and gets stuck writing `s = s.replace(";", "")` over and over
  until the 200 tokens run out.

With both methods, then, the cross-entropy got better and the palindrome got
worse, and the two results don't contradict each other. Held-out loss measures
many small shifts in probability, each made after a correct beginning; greedy
decoding turns small shifts into different answers; and three answers are
anecdotes, from which I wouldn't conclude anything.

To improve the answers for real, I would next try more data and more epochs
and a learning-rate sweep, and judge the results with an evaluation that checks
what the model writes, on hundreds of tasks. Chapter 27 builds evaluations of
that kind, a program that checks a maths answer and one that runs Python against
unit tests, and then trains on them.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-26).

- **P1.** A chat is these seven tokens: `<user>` `2` `+` `2` `<assistant>` `4`
  `<end>`. Each position predicts the next token, and only the answer and its
  `<end>` count. Which positions have a loss?
- **P2.** The teacher gives its two best tokens 0.6 and 0.3, and the other tokens
  0.1 together. The student gives 0.5, 0.25 and 0.25. Compute the KL divergence with
  that one tail bin.
- **I1.** The tail was in fact two tokens: 0.05 and 0.05 for the teacher, 0.2 and 0.05
  for the student. Compute the KL again without the bin. What did the bin
  hide?

## Exercises

1. Hinton's paper adds the two losses together. Run `distill.py --kl 1 --ce
   0.5 --out both`. Can one student improve on both columns of the table?
   Predict first, from the directions the two losses pull in.
2. Hinton's distillation softens both distributions with a temperature T > 1
   (and scales the loss by T²). Implement temperature for the top-k plus tail
   loss. What's the right way to re-temper a truncated distribution?
3. Store more of the teacher: k = 8, 32 and 128. How much teacher mass and
   held-out KL does each buy, against disk and time?
4. Try on-policy distillation: let the student generate answers and score
   them with the teacher (`teacher.c` already returns everything needed).
   Training on its own outputs fixes the mismatch between what the student
   sees in training (teacher-forced text) and at inference (its own text).
5. Distill with LoRA, chapter 30's adapters: freeze the model and train
   rank-16 matrices beside it. Compare memory, speed, and held-out KL.
6. Write your own kernel: replace the chunked head and loss with a custom
   `torch.autograd.Function` that computes the gradient with respect to the
   hidden states in its forward pass (the Liger approach). Measure peak memory
   with `torch.cuda.max_memory_allocated`.

## Further reading

- Hinton, Vinyals and Dean, "Distilling the knowledge in a neural network", 2015. <https://arxiv.org/abs/1503.02531>
- Buciluǎ, Caruana and Niculescu-Mizil, "Model compression", KDD 2006. The earlier idea of training a small model on a big one's outputs. <https://doi.org/10.1145/1150402.1150464>
- Wei et al., "Finetuned language models are zero-shot learners", ICLR 2022. Instruction tuning, a form of supervised fine-tuning. <https://arxiv.org/abs/2109.01652>
- Ouyang et al., "Training language models to follow instructions with human feedback", 2022. InstructGPT: supervised fine-tuning, then reinforcement learning. <https://arxiv.org/abs/2203.02155>
- Zhou et al., "LIMA: less is more for alignment", 2023. Fine-tuning on 1,000 chosen examples. <https://arxiv.org/abs/2305.11206>
- Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", 2017. <https://arxiv.org/abs/1612.00796>
