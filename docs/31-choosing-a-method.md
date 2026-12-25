# 31. Choosing a method, and what is still open

**Read:** nothing new: this chapter looks back at chapters 26 to 30.

Chapters 26 to 30 took trained models and changed them in eight ways: plain
fine-tuning, distillation, RL from a reward model, DPO, RL from a verifier,
self-distillation, a decision read from a few output tokens, and the two ways
of making all of it cheaper, LoRA and quantization. Each chapter ran its method
on real data and measured what came out. This one puts the methods side by side:
what each needs, what it changes, and when it is the right tool, with cases from
outside this book where it was. The second half is about what nobody knows yet.

## The methods side by side

| method | what you need | what it changes | what it costs | in this book |
|---|---|---|---|---|
| plain fine-tuning | good answers to learn from | habits, format and tone; some knowledge | one pass over the data; the data is the expense | chapter 26: held-out cross-entropy 1.385 to 1.321 |
| distillation | a bigger model, with the same vocabulary for logits | pulls the student's distribution toward the teacher's, at every token | running the teacher over the data | chapter 26: KL to the teacher 0.543 to 0.503 |
| RL from a reward model | comparisons by people, a reward model trained on them | style and helpfulness, as people judge them | a sampling loop, and a reward model to be gamed | chapter 27: a reward model that agrees with people 61% of the time |
| DPO | the same comparisons | the same, without sampling | two forward passes per pair | chapter 27 |
| RL from a verifier | a program that checks, and problems the model solves sometimes | how often the first try is right | sampling, most of the time | chapter 27: Python 26.4% to 37.8%, pass@16 unchanged |
| self-distillation | a checker, or a prompt that makes the model better | makes what the model does with help, or now and then, routine | sampling once per round, then fine-tuning | chapter 28 |
| a decision from option tokens | labelled examples of a closed question | answers become probabilities over the options | as fine-tuning; one pass to answer | chapter 29: yes/no 65.9% to 79.1%, calibrated |
| LoRA | any of the above | trains a small correction beside frozen weights | less memory for gradients and optimizer | chapter 30: unseen task 65.4% (full) against 79.6% |
| quantization | a trained model | size and speed, with damage to measure | nothing at training time | chapter 30: trained tasks flat at 4 bits, unseen task −9 points |

<!-- GPU: chapter 28's row, "in this book" column: self_distill MBPP before -> after -->

Two columns of that table decide most choices: what you have (answers, a bigger
model, comparisons, a checker, labels, or only the model itself) and what you
want to change (the shape of the answers, their quality on one skill, the cost of
running the model).

## Which method, when

**The model can do the task, but answers in the wrong shape.** Wrong format,
wrong tone, too long, no stop: plain fine-tuning on a few hundred to a few
thousand examples of the shape you want. LIMA (Zhou et al., 2023) did it for a
65B model with 1,000 examples, and InstructGPT's first stage was exactly this.
A verifier that insists on a format teaches it too, and fast: chapter 27's maths
run spent its first 50 steps learning to write `Answer:`, not maths.

**A bigger model does the task well, and you need a smaller one.** Distil.
Gemma 2's 2B and 9B models were trained by knowledge distillation from a larger
model instead of on next tokens (Gemma Team, 2024). DeepSeek-R1's authors ran
the comparison that matters for a small team (DeepSeek-AI, 2025): RL alone, for
over 10,000 steps on Qwen2.5-32B, scored 47.0 on the AIME 2024 maths exam
(pass@1), and the same base model fine-tuned on 800,000 answers written by
DeepSeek-R1 scored 72.6. Their conclusion was that distilling a stronger model
into a smaller one works far better than RL on the small one, and costs far
less.

**A program can check the answers.** Unit tests, an answer key, a compiler, a
JSON schema, a proof checker: RL from the verifier. Tülu 3 (Lambert et al., 2024)
added RLVR after fine-tuning and DPO; DeepSeek-R1-Zero was trained by RL on
maths, code and logic problems with rewards computed by rules. Before you start, check the two things chapter 27
measured: that the model solves your problems some of the time (a group of 8 at
p = 0.02 has something to teach 15 times in 100), and what pass@k says about how
far RL can take it. Then read some answers that earned reward.

**Quality is a matter of judgement.** Helpful, polite, safe, on-brand: no
program checks these, so collect comparisons and train on them, with a reward
model and RL or directly with DPO. InstructGPT (RLHF) was preferred by people to
a model a hundred times its size. Llama 3 (Grattafiori et al., 2024) used a
reward model to pick among its own samples, then DPO; its authors tried PPO and
found that DPO needed less compute at their scale and did better. Zephyr used
DPO on comparisons made by a large model. Whichever you use, check what your
reward rewards: chapter 27's reward model liked length, agreement and "glad".

**You have a checker but not the budget for an RL loop, or the model needs a
long prompt to do the task well.** Self-distillation: sample, filter, fine-tune,
or fine-tune the model without the prompt on what it wrote with it. Code Llama -
Instruct's training data included about 14,000 solutions that a model wrote and
unit tests accepted. The SMS neuron of chapter 28 shows the failure to avoid: without a
checker, a model learning from its own confident answers learns its own bias.

**The task is a closed decision.** Spam or not, which team, how urgent: read the
probabilities of the option tokens and train with cross-entropy over the
options, as in chapter 29. Llama Guard (Inan et al., 2023), a safety classifier
built from Llama 2 7B, works this way: it answers "safe" or "unsafe", each a
single token, and its score is the probability of the first token.

**Memory is short, or you need many variants.** LoRA, or QLoRA when even the
frozen weights don't fit in 16 bits (chapter 30). A correction is tens of
megabytes, so one base model can carry one per customer or per task.

**Serving costs too much.** Quantize, to 4 to 6 bits, and choose the number of
bits by scoring the task you care about: chapter 30's trained tasks didn't notice
4 bits, and the unseen task lost 9 points.

### In what order

Real recipes chain these methods, and the order has reasons.

- InstructGPT: plain fine-tuning, then a reward model, then PPO.
- Llama 3: a reward model, then six rounds of rejection sampling with it,
  fine-tuning and DPO.
- Tülu 3: plain fine-tuning, then DPO, then RLVR.
- DeepSeek-R1: RL, then rejection sampling from the RL model to make 800,000
  examples, which served both to fine-tune the final model and to distil small
  ones.

Fine-tuning comes first because RL can only learn where rewards vary: a model
that never writes the `Answer:` line, or never finishes a code block, gives
groups that are all zero. Preferences and verifiers come next, on a model that
already has the shape. Distillation and quantization come last, because they
copy and compress whatever the earlier stages made.

## What is still open

Each question below has evidence on more than one side, and a place in this
repository to start testing it yourself. None of them is settled.

**Does RL teach new skills, or only sharpen old ones?** Chapter 27's run raised
pass@1 from 15.5% to 33.0% and left pass@16 at 52.0%. Yue et al. (2025) found the
same pattern across models and algorithms, and treated the starting model as an
upper bound for RLVR. Liu et al. (2025) trained far longer, with a KL penalty and
the reference model reset from time to time, and reported problems solved that
the starting model couldn't solve at any number of tries. What decides between
the two? To start: `rlvr_code.py` with `--passk 64` on all 500 test problems,
then a longer run with the KL penalty of `grpo.py` added.

**Can a reward be trusted at all?** Shao et al. (2025) trained Qwen2.5-Math-7B
with GRPO and rewards assigned *at random*, and its MATH-500 score rose by 21.4
points, against 29.1 with the true rewards; the same trick did little for Llama 3
or OLMo 2. They traced it to the clipping, which amplifies habits the model
already has. Every RL run in this book used a Qwen2.5 model. To start: run
`rlvr_code.py` with a reward that ignores the tests (a coin flip per attempt),
the control experiment that chapter 27 didn't run.

**Rewards for what no program can check.** Reward models learn surface features
of their data (chapter 27's learned "yes" and "glad"; Singhal et al. on length).
Asking a strong model for the comparisons instead of people (Bai et al., 2022,
"Constitutional AI"; Lee et al., 2023, who found RL from AI feedback comparable
to RL from human feedback) moves the problem to the judging model's own biases.
To start: train `preferences.py` on pairs whose answers have the same length
(chapter 27, exercise 7) and see what is left to learn.

**Credit for each step.** An outcome reward tells a long answer only that it
failed. Process rewards grade each step: Lightman et al. (2023) found that a
reward model trained on 800,000 human labels for individual steps beat one
trained on final answers, on the MATH data set, and Uesato et al. (2022) found
that outcome-based training gave final answers as good, but reasoning with more
errors in it. Human labels for steps are expensive. To start: GSM8K's worked
solutions mark each calculation, as in `<<16-3-4=9>>` in chapter 27's checker
output, and a program can check every one of them in a model's answer.

**Specializing without forgetting.** Chapter 27's RL run kept its arithmetic and
lost the `Answer:` line; chapter 30's LoRA kept an unseen task that a full
fine-tune lost. RL forgets less than plain fine-tuning (Shenfeld, Pari and
Agrawal, 2025), and fine-tuning on the model's own rewording forgets less than on
someone else's text (Yang et al., 2024), but there is no recipe yet that says how
much a given fine-tune will cost elsewhere. A related idea is to train
specialists separately and add their weight changes together: Ilharco et al.
(2023) call a fine-tune's change of weights a task vector, and found that adding
task vectors can improve several tasks at once. To start: chapter 30 computed D,
the change of weights, from chapter 29's saved models; compute the change that
`self_distill.py` makes too, add both to the original model, and score all four
of chapter 29's tasks and MBPP.

**Distillation that learns from its own mistakes.** Chapter 26 trained the
student on text it never wrote, and in use it reads its own words. On-policy
distillation (Agarwal et al., 2024) lets the student write and the teacher score
every token of what it wrote: the dense signal of distillation with the
on-policy data of RL. To start: chapter 26's exercise 4; `teacher.c` already
returns everything needed.

**Small specialists or one generalist?** Belcak et al. (2025) argue that most
calls an AI agent makes are narrow and repetitive, and that small models are
good enough, and cheaper, for them. phi-1 (Gunasekar et al., 2023), 1.3B
parameters trained on carefully chosen and generated code, passed 50.6% of
HumanEval. To start: make a Python specialist out of the 0.5B model with
chapter 28, LoRA and 4-bit weights, and compute its cost per solved MBPP problem
against the 35B teacher of chapter 26, served by llama.cpp.

**Learning at test time.** TTRL (Zuo et al., 2025) runs RL on unlabelled test
questions, with the majority answer of many attempts as the reward, and reports
large gains, among them Qwen2.5-Math-7B's pass@1 on AIME 2024 roughly tripled.
Chapter 28's SMS neuron showed how a model's own majority can drift. When does
voting stay honest? To start: exercise 6 of chapter 28, then the same with
GSM8K's test questions in `rlvr.py`, with `anywhere` as the vote.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-31).

- **P1.** A model answers your customers correctly, but in the wrong tone, and you
  have 300 replies in the right one. Which method, and why not RL?
- **P2.** On your problems, with unit tests, a model passes 2% of first tries and
  30% within 16. Would you start with RL (groups of 8) or with rejection sampling?
  Use chapter 27's formula.
- **P3.** A quantized model scores 79% on your 300 test questions, and the
  original 80%. Is that a loss?
- **I1.** For P3, compute the standard error of each score and of their
  difference, treating them as independent.

## Exercises

1. Pick a task from your own work. Write down what you have (answers, a bigger
   model, comparisons, a checker, labels) and choose a method with the table
   above. Then write down the cheapest experiment that would prove the choice
   wrong.
2. Run chapter 28's self-distillation, then chapter 27's RL on its result, and
   compare with RL from the start. Does fine-tuning first make more groups
   useful, as *In what order* predicts?
3. Take one of the open questions and its starting point, and run it. Write the
   result up as chapter 27 does: the numbers, how much of them is noise, and what
   one run can't tell you.

## Further reading

- Zhou et al., "LIMA: less is more for alignment", 2023. <https://arxiv.org/abs/2305.11206>
- Gemma Team, "Gemma 2: improving open language models at a practical size", 2024. Distillation instead of next-token training. <https://arxiv.org/abs/2408.00118>
- DeepSeek-AI, "DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning", 2025. Appendix F.1 compares distillation with RL. <https://arxiv.org/abs/2501.12948>
- Lambert et al., "Tülu 3: pushing frontiers in open language model post-training", 2024. An open recipe, with its data. <https://arxiv.org/abs/2411.15124>
- Grattafiori et al., "The Llama 3 herd of models", 2024. <https://arxiv.org/abs/2407.21783>
- Inan et al., "Llama Guard: LLM-based input-output safeguard for human-AI conversations", 2023. <https://arxiv.org/abs/2312.06674>
- Shao et al., "Spurious rewards: rethinking training signals in RLVR", 2025. <https://arxiv.org/abs/2506.10947>
- Bai et al., "Constitutional AI: harmlessness from AI feedback", 2022. <https://arxiv.org/abs/2212.08073>
- Lee et al., "RLAIF vs. RLHF: scaling reinforcement learning from human feedback with AI feedback", 2023. <https://arxiv.org/abs/2309.00267>
- Lightman et al., "Let's verify step by step", 2023. <https://arxiv.org/abs/2305.20050>
- Uesato et al., "Solving math word problems with process- and outcome-based feedback", 2022. <https://arxiv.org/abs/2211.14275>
- Ilharco et al., "Editing models with task arithmetic", ICLR 2023. <https://arxiv.org/abs/2212.04089>
- Agarwal et al., "On-policy distillation of language models: learning from self-generated mistakes", ICLR 2024. <https://arxiv.org/abs/2306.13649>
- Belcak et al., "Small language models are the future of agentic AI", 2025. <https://arxiv.org/abs/2506.02153>
- Gunasekar et al., "Textbooks are all you need", 2023. phi-1. <https://arxiv.org/abs/2306.11644>
- Zuo et al., "TTRL: test-time reinforcement learning", 2025. <https://arxiv.org/abs/2504.16084>
