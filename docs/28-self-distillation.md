# 28. Self-distillation: one skill instead of a generalist

**Read:** `python/llm/self_distill.py`, then `prompt_ids`, `check` and `report`
in `python/llm/rlvr_code.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/self_distill.py                                      # with examples in the teacher's prompt
    uv run --group llm llm/self_distill.py --shots 0 --out self_distill_plain   # without them

On the Radeon 8060S the first took 48 minutes and the second 56, run side by
side on the one GPU; either alone would take less.

Qwen2.5-0.5B-Instruct answers questions about history, writes poems, adds up
prices and writes Python, all of it a little. A product usually needs one of
those things, done reliably. Chapter 26 had two ways to make a model better at
something: fine-tune it on answers that someone wrote, or distil a bigger model
into it. This chapter uses neither. Apart from three worked examples, nobody
writes an answer for it, and no other model is involved. The model teaches
itself.

That sounds like lifting yourself by your own bootstraps, and it works because
the teacher is the model *under better conditions*: shown worked examples, or
allowed many tries with a checker that picks out the good ones. Fine-tuning on
what that teacher writes moves the better conditions into the weights, so that
the model does without help, at the first try, what it could only do with help,
or now and then.

## A better self to learn from

There are three common ways to make a model better than its everyday self, and
each gives a kind of self-distillation.

**More context.** A model does better with instructions and examples in its
prompt. The model with the long prompt is the teacher, the same model without
it is the student, and training the student on the teacher's answers is
**context distillation**, a name from Askell et al. (2021), who used it to build
a long prompt of helpful, honest conversation into the model itself. Snell, Klein
and Zhong (2022) showed the same for task instructions and for the working-out a
model writes before an answer: the student learns to give the final answer
without the instructions and without writing the working-out.

**More attempts, and a filter.** A model that is right one time in four is right
some of the time on most problems. Draw several attempts, keep the ones a
checker accepts, and fine-tune on those: this is **rejection sampling
fine-tuning**. Repeated with the improved model, it is also called expert
iteration, and it has several names in the literature. STaR (Zelikman et al.,
2022) used it for reasoning: a 6B model trained on its own right answers did
about as well on CommonsenseQA as a fine-tuned model 30 times its size. ReST-EM (Singh et al., 2023) used it on maths and on coding
problems with PaLM 2, and beat fine-tuning on human-written solutions.

**More thinking.** A model that writes out its reasoning first is often right
more often than one that answers at once. Keep the answers it reached that way,
and train it to give them directly (Yu et al., 2024, called this distilling
System 2 into System 1, after the two systems of chapter 29).

The older meaning of self-distillation, from image classification, is closest
to the first: a network trained to match the soft predictions of a network like
itself. Furlanello et al. (2018)
trained students identical in shape to their teachers, and the students did
better than the teachers. The old name for the second is **self-training**: a
classifier labels unlabelled data, and learns from its own labels (Yarowsky,
1995). The next section builds it on real messages.

## Compared with RL

Chapter 27 ended with a remark: seen from the loss, RL is fine-tuning on the
model's own attempts, with negative weights for the bad ones. Rejection sampling
fine-tuning is the same thing with weight 1 for an attempt that passed and 0 for
one that failed. With a reward of 1 or 0, that is the policy gradient with a
baseline of 0, the noisiest choice in chapter 27's table, and the weights are
never negative, so a wrong answer is never pushed down: it only gets less likely
because the right ones take its probability.

Three differences follow, and they decide when to use which:

- RL learns nothing from a problem the model always solves (its group's
  advantages are all 0). Rejection sampling learns from it every time, making a
  sure answer surer, and with it the habits of that answer, such as its length.
- RL must sample from the policy it is training, because the policy gradient is
  an average over the policy's own samples. Rejection sampling may sample from
  anything, and that is what allows the teacher to differ from the student, by
  its prompt, its number of tries, or its size.
- Both learn only from answers the sampler can reach. A problem the teacher
  never solves gives no data at all, so neither method can teach a skill the
  model lacks; they make a skill it shows now and then into one it shows every
  time. Chapter 27's pass@16 was the measure of that limit.

## Build it: a classifier that teaches itself

The SMS Spam Collection (Almeida, Gómez Hidalgo and Yamakami, 2011) holds 5,574
real text messages in English, each labelled as spam or not; 747 are spam. They
come from public sources, among them a UK forum where people posted the spam they
received, and messages that students in Singapore gave to a research corpus. The program pretends that someone labelled only 200 of the
messages, trains chapter 1's neuron on them, and then lets the neuron label the
other 3,800 itself and learn from its own labels, three rounds in a row. It
tries three ways of choosing which of its own labels to learn from:

- the labels it is at least 90% sure of, with no checker at all;
- its best guess for each message, kept only if a checker says it is right;
- eight guesses for each message, drawn with the neuron's probabilities, kept
  if the checker says one is right: rejection sampling, with eight attempts.

In this toy the checker is the true label, which you wouldn't have. What matters
is what the neuron learns from: only its own guesses, and only those that get
through. For code, chapter 27's test runner plays the checker, and it exists for
problems that nobody has solved. Save as `python/mine/selftrain.py` (it
downloads 0.2 MB the first time):

```python
import re
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
data = Path(__file__).with_name("sms.zip")
if not data.exists():
    urlretrieve(URL, data)
lines = zipfile.ZipFile(data).read("SMSSpamCollection").decode().strip().split("\n")
spam = np.array([l.startswith("spam") for l in lines], dtype=float)
texts = [l.split("\t", 1)[1].lower() for l in lines]

rng = np.random.default_rng(0)
order = rng.permutation(len(texts))
test, pool = order[:1574], order[1574:]
labelled, unlabelled = pool[:200], pool[200:]        # 200 messages someone labelled; 3,800 nobody did

counts = Counter(w for i in pool for w in set(re.findall(r"[a-z0-9£$]+", texts[i])))
vocab = {w: j for j, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}
X = np.zeros((len(texts), len(vocab)), np.float32)   # X[i, j] = 1 if message i has word j
for i, t in enumerate(texts):
    for w in re.findall(r"[a-z0-9£$]+", t):
        if w in vocab:
            X[i, vocab[w]] = 1

def fit(rows, y, steps=300, lr=0.5):
    """One sigmoid neuron (chapter 1) trained on messages `rows` with labels y."""
    A, w, b = X[rows], np.zeros(len(vocab), np.float32), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A @ w + b)))
        w -= lr * (A.T @ (p - y) / len(rows) + 1e-3 * w)
        b -= lr * np.mean(p - y)
    return lambda r: 1 / (1 + np.exp(-(X[r] @ w + b)))

def show(name, model, extra=""):
    said = model(test) > 0.5
    print(f"{name:30} right {np.mean(said == spam[test]):.1%}  spam caught {np.mean(said[spam[test] == 1]):.1%}{extra}")

def self_train(first, choose, rounds=3):
    """Label the unlabelled messages with the model, keep what `choose` accepts, retrain."""
    model = first
    for r in range(rounds):
        keep, y = choose(model(unlabelled))
        model = fit(np.concatenate([labelled, unlabelled[keep]]), np.concatenate([spam[labelled], y[keep]]))
        show(f"  round {r + 1}", model, f"  ({keep.sum()} own labels, {y[keep].sum():.0f} spam)")

def sure(p):                                         # no checker: keep the labels it is 90% sure of
    return np.maximum(p, 1 - p) >= 0.9, (p > 0.5).astype(float)

def checked(tries):                                  # a checker accepts right labels only
    def choose(p):
        keep, y = np.zeros(len(p), bool), np.zeros(len(p))
        for t in range(tries):
            guess = (p > 0.5) if tries == 1 else rng.random(len(p)) < p
            new = (guess == spam[unlabelled]) & ~keep
            y[new], keep = guess[new], keep | new
        return keep, y
    return choose

print(f"{len(test)} test messages, {spam[test].sum():.0f} of them spam; "
      f"{spam[unlabelled].sum():.0f} spam among the {len(unlabelled)} unlabelled")
show("all 4,000 labelled", fit(pool, spam[pool]))
first = fit(labelled, spam[labelled])
show("200 labelled", first)
for name, choose in (("its own sure labels", sure), ("checked, its best guess", checked(1)),
                     ("checked, 8 sampled guesses", checked(8))):
    print(name)
    self_train(first, choose)
```

```
$ uv run mine/selftrain.py
1574 test messages, 204 of them spam; 514 spam among the 3800 unlabelled
all 4,000 labelled             right 97.7%  spam caught 82.4%
200 labelled                   right 93.9%  spam caught 52.9%
its own sure labels
  round 1                      right 89.8%  spam caught 21.6%  (3321 own labels, 77 spam)
  round 2                      right 87.2%  spam caught 1.5%  (3448 own labels, 18 spam)
  round 3                      right 87.0%  spam caught 0.0%  (3665 own labels, 0 spam)
checked, its best guess
  round 1                      right 95.0%  spam caught 61.8%  (3555 own labels, 269 spam)
  round 2                      right 95.2%  spam caught 62.7%  (3605 own labels, 319 spam)
  round 3                      right 95.5%  spam caught 65.2%  (3616 own labels, 330 spam)
checked, 8 sampled guesses
  round 1                      right 96.9%  spam caught 76.0%  (3733 own labels, 447 spam)
  round 2                      right 97.5%  spam caught 80.4%  (3778 own labels, 492 spam)
  round 3                      right 97.5%  spam caught 80.4%  (3775 own labels, 489 spam)
```

With 200 labels the neuron catches 53% of the spam; with all 4,000 it catches 82%.
The question is how much of that gap its own labels can close.

Without a checker, they make it worse, and quickly. The neuron is surer about
ordinary messages than about spam, so the labels it is 90% sure of hold 77 spam
among 3,321 messages (2%, where the real share is 14%). Trained on those, the
next neuron believes spam is rarer still, is sure of even fewer spam messages,
and after three rounds it catches none at all. Its accuracy, 87.0%, is exactly
that of calling every message ordinary. This is **confirmation bias**: a model
that learns from its own confident answers learns its own mistakes, more
confidently each time. On a much larger scale, Shumailov et al. (2024) found that
models trained generation after generation on unfiltered output of the previous
generation lose the rare parts of the distribution first; they called it model
collapse. Spam was the rare part here.

With a checker on the best guess, each round adds the messages the neuron got
right, and spam caught climbs to 65%. It stops there because the neuron only
ever learns from spam it already recognizes: 330 of the 514 spam messages after
three rounds. The other 184 never get a right label, so they never teach it
anything.

With eight guesses drawn from its probabilities, a message the neuron calls spam
with probability 0.2 gets the label spam at least once in eight tries with
probability 1 − 0.8⁸ = 0.83, and the checker keeps it. By round 2 it has seen 492
of the 514 spam messages labelled correctly, and it catches 80.4%, close to the
82.4% of the neuron trained on all 4,000 true labels. Sampling is what reaches the
answers the model isn't sure of, and the checker is what makes it safe to learn
from them. Both halves come back in the real run.

## The real run: Python, by itself

`self_distill.py` takes the model and task of chapter 27's code run (Qwen2.5-0.5B-
Instruct and MBPP, judged by `judge.py`) and does without the reward weights.
Each round has three steps:

1. **Teach.** The model writes 8 attempts at each of the 464 training problems,
   at temperature 1. With `--shots 3` (the default) it first sees three solved
   problems in its prompt, as earlier turns of the conversation: MBPP's tasks 2,
   3 and 4, three of the ten that MBPP sets aside for prompts, each answered with
   a bare code block. That model, examples included, is the teacher.
2. **Filter.** `judge.py` runs each attempt against its problem's three tests.
   Of the attempts that pass, up to 4 different ones per problem are kept.
3. **Learn.** The model is fine-tuned on what was kept, with chapter 26's loss on
   the answer tokens, two passes at a learning rate of 10⁻⁵, 16 answers per step.
   The examples are taken out of the prompt: the student sees exactly the prompt
   of chapter 27, and learns to answer it as the teacher did.

There are two rounds, the second sampling from the model the first one made.
`--shots 0` removes the examples, which leaves rejection sampling alone; the
difference between the two runs is what the examples add. Like
`rlvr_code.py`, the script scores the 500 test problems before and after each
round, and pass@k and GSM8K before and after the last.

A small test run of the script, on 16 training problems with a single
optimizer step, already showed what the examples do. Its answers to the test
problems went from 235 tokens to 36: the teacher's examples are bare code
blocks, so its answers were bare code blocks, and the student copied that form
long before it could have learned anything about Python. Context distillation
moves everything the context does, the format included.

## Results

Both runs, side by side on the Radeon 8060S. Greedy answers to the 500 test
problems, after each round:

| | attempts kept (of 3,712) | problems solved at least once (of 464) | all tests pass | only the shown test | a code block | tokens per answer |
|---|---:|---:|---:|---:|---:|---:|
| before | | | 26.4% | 6.8% | 97.8% | 251 |
| with examples, round 1 | 627 | 221 | 28.4% | 8.0% | 99.4% | 44 |
| with examples, round 2 | 734 | 240 | 26.6% | 8.6% | 99.8% | 37 |
| without, round 1 | 541 | 224 | 29.8% | 5.6% | 98.4% | 252 |
| without, round 2 | 785 | 261 | 30.8% | 5.8% | 98.6% | 231 |

Sampled answers (16 per problem, 200 problems) and GSM8K (500 problems), before
and after the second round, with chapter 27's RL run on the same model and the
same test problems:

| | pass@1 | pass@4 | pass@16 | GSM8K, on an `Answer:` line | GSM8K, in any form |
|---|---:|---:|---:|---:|---:|
| before | 15.5% | 34.4% | 52.0% | 8.0% | 42.6% |
| with examples | 19.5% | 35.8% | 49.0% | 0.8% | 4.8% |
| without | 22.5% | 41.0% | 55.5% | 0.2% | 40.0% |
| chapter 27, RL | 33.0% | 42.8% | 52.0% | 1.4% | 43.4% |

A round took 17 to 25 minutes, scoring included, with the two runs sharing the
GPU.

The examples, which were meant to make the teacher better, made the result
worse. With them, the answers went from 251 tokens to 44 in the first round and
37 in the second: the teacher wrote bare code blocks because its examples were
bare code blocks, and the student learned that form, as the small test run
predicted. The skill barely moved. All tests rose to 28.4% after the first round
and fell back to 26.6% after the second, both within two standard errors (about
2 points for 500 problems) of where it started, and pass@16 went from 52.0% to
49.0%. The cost was large. On GSM8K, the share right in any form fell from 42.6%
to 4.8%, because the model now answers a word problem the way it answers a
programming task, with a Python function and no number:

```python
def calculate_daily_sales():
    total = 0
    for i in range(7):
        if i % 3 == 0:
            total += 3
        else:
            total += 4
    return total * 2
```

That was its whole answer to GSM8K's first test question, about how much Janet
makes each day from her ducks' eggs. Context distillation moved everything the examples
did, and the most visible thing they did was the format.

Without the examples, rejection sampling alone helped a little and cost little.
All tests rose from 26.4% to 29.8% and then 30.8%, about two standard errors, so
probably real but small. pass@1 rose from 15.5% to 22.5%. The answers kept their
explanations (231 tokens), and GSM8K in any form held at 40.0%, against 42.6%
before, about one standard error lower. The `Answer:` line went the way it went
in chapter 27, from 8.0% to 0.2%: nothing in either training asks for it. pass@16
rose from 52.0% to 55.5%, but with 200 problems a share near one half has a
standard error of about 3.5 points, so this run can't say whether training on
its own correct answers widened what the model can solve or only kept it.

Both runs grew their harvest from round to round: problems solved at least once
went from 221 to 240 with examples and from 224 to 261 without. Each round's
model was a better teacher for the next, which is the loop STaR and ReST-EM rely
on. Two rounds were too few to see where it stops.

Against chapter 27's RL, which ran for 1 hour 43 minutes alone, rejection
sampling got about two fifths of the gain, in all tests (4.4 points against
11.4) and in pass@1 (7.0 against 17.5), in about half the time. One run of each, with one seed,
can't rank the methods, and RL here had a longer budget. What the comparison does
show is that both kept the maths (43.4% and 40.0% in any form), and that a
prompt for the teacher is a stronger lever than it looks, in either direction.
Had the examples explained their code, the student would have learned to
explain; these didn't, and it learned not to.

## What specializing costs

Fine-tuning on one task pulls on the weights that hold everything else, and
nothing in the loss protects what the task doesn't mention: chapter 26 called it
catastrophic forgetting. Both runs measure it on GSM8K, a task they never train
on. Chapter 27's RL run on the same Python problems is the comparison: it kept
the arithmetic (42.6% right in any form before, 43.4% after) and lost the habit of
the `Answer:` line (8.0% to 1.4%).

Two recent results suggest which methods forget less. Shenfeld, Pari and Agrawal
(2025) compared RL with plain fine-tuning at the same performance on a new task,
and found that RL kept prior skills much better. How much a method forgot was
predicted by how far it moved the model, measured as the KL divergence between
the new model and the old on the new task, and RL, sampling from the model
itself, tends to find the solution closest to where it started. Yang et al.
(2024) attacked forgetting from the other side: before fine-tuning on a data set,
they had the model rewrite the data set's answers in its own words, and
fine-tuning on the rewritten answers forgot less, with the same or better
results on the task. Self-distillation's data is the model's own writing from the
start, which puts it between the two: closer to the model than someone else's
answers, further than RL's samples, because the teacher's prompt is not the
student's.

If you specialize a model, measure what it loses on a task you care about and
didn't train on. Then, if it loses too much, the cheap remedies are the ones from
earlier chapters: a lower learning rate and fewer passes; general examples mixed
into the specialized ones; and LoRA, which in chapter 30 kept the unseen task far
better than a full fine-tune did.

## Real examples

- **Code Llama - Instruct** (Rozière et al., 2023) was trained on data that
  models wrote and tests checked. Llama 2 70B wrote 62,000 interview-style
  programming questions (52,000 after removing duplicates). For each one, Code
  Llama 7B wrote unit tests and ten solutions, and the first solution that passed
  the tests was kept: about 14,000 examples, with no human-written answers.
- **Llama 3** (Grattafiori et al., 2024) built its fine-tuning data in six rounds.
  In each, a reward model chose among answers sampled from the current model
  (rejection sampling with a learned checker), the model was fine-tuned on the
  choices, and then trained with DPO.
- **DeepSeek-R1** (DeepSeek-AI, 2025) collected its fine-tuning data on reasoning
  by rejection sampling from its own checkpoint after a first stage of RL, about
  800,000 examples in all with the non-reasoning ones, and used the same data to
  distil smaller Qwen and Llama models.
- **Self-improvement without a checker.** Huang et al. (2022) let a 540B model
  answer each question many times, kept the answers on which most attempts agreed
  (majority vote, in place of an answer key), and fine-tuned on them; its GSM8K
  score rose from 74.4% to 82.1%. Exercise 6 tries the same in `selftrain.py`,
  where it is much less safe: a vote among attempts is only as good as the model,
  and the SMS neuron's majority is wrong about spam.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-28).

- **P1.** A group of 8 attempts has 2 right ones. Give the weights that GRPO
  (chapter 27) and rejection sampling fine-tuning put on each attempt. Which of
  the two lowers the probability of the wrong attempts directly?
- **P2.** A problem is solved by an attempt with probability p. With 8 attempts,
  how likely is it that at least one is kept, for p = 0.05, 0.3 and 1? Compare
  with the chance that a GRPO group of 8 has something to teach.
- **P3.** In round 1 of the run without a checker, the neuron's sure labels held
  77 spam among 3,321 messages, while 514 of the 3,800 unlabelled messages are
  spam. What share of spam does each of those make? Why does the next neuron catch
  less spam?
- **I1.** Compute P2 for p from 0.05 to 1 in steps of 0.05, for both methods. For
  which p do they differ most?

## Exercises

1. Distil the context at the token level: instead of fine-tuning on the
   teacher's sampled answers, run the teacher (the model with its examples) and
   the student (without) on the same answer, and minimize the KL divergence
   between their next-token distributions, with chapter 26's loss. Teacher and
   student share a vocabulary, so the whole distribution can be used.
2. Run `self_distill.py --rounds 4`. Does the third round still help? Watch
   pass@16, and how many different answers survive the filter per problem.
3. ReST-EM fine-tunes the *original* model in every round, on the newest data,
   rather than the model of the round before. Change `main` to do that, and
   compare.
4. Mix 1,000 of chapter 26's chats into the training data of each round. What
   happens to GSM8K, and to MBPP?
5. Self-distil with LoRA (chapter 30) instead of the full weights. Compare what
   both runs lose on GSM8K.
6. In `selftrain.py`, replace the checker by a vote: draw 8 guesses per message
   and keep the majority label if at least 6 agree. What happens, and why?
7. Fix the run without a checker: keep the most confident 10% of messages from
   each class instead of everything above 0.9. Does spam still disappear?
8. Ask the model to restate MBPP's reference solutions in its own words (Yang et
   al.'s rewriting), keep the restatements that pass the tests, and compare
   fine-tuning on those with fine-tuning on the reference solutions themselves:
   MBPP score, and what is lost on GSM8K.

## Further reading

- Askell et al., "A general language assistant as a laboratory for alignment", 2021. Introduces context distillation. <https://arxiv.org/abs/2112.00861>
- Snell, Klein and Zhong, "Learning by distilling context", 2022. <https://arxiv.org/abs/2209.15189>
- Zelikman et al., "STaR: bootstrapping reasoning with reasoning", NeurIPS 2022. <https://arxiv.org/abs/2203.14465>
- Gulcehre et al., "Reinforced self-training (ReST) for language modeling", 2023. <https://arxiv.org/abs/2308.08998>
- Singh et al., "Beyond human data: scaling self-training for problem-solving with language models", 2023. ReST-EM. <https://arxiv.org/abs/2312.06585>
- Yuan et al., "Scaling relationship on learning mathematical reasoning with large language models", 2023. Rejection sampling fine-tuning. <https://arxiv.org/abs/2308.01825>
- Huang et al., "Large language models can self-improve", 2022. <https://arxiv.org/abs/2210.11610>
- Wang et al., "Self-Instruct: aligning language models with self-generated instructions", 2022. <https://arxiv.org/abs/2212.10560>
- Yu, Xu, Weston and Kulikov, "Distilling System 2 into System 1", 2024. <https://arxiv.org/abs/2407.06023>
- Rozière et al., "Code Llama: open foundation models for code", 2023. <https://arxiv.org/abs/2308.12950>
- Grattafiori et al., "The Llama 3 herd of models", 2024. <https://arxiv.org/abs/2407.21783>
- Furlanello et al., "Born again neural networks", ICML 2018. <https://arxiv.org/abs/1805.04770>
- Xie et al., "Self-training with Noisy Student improves ImageNet classification", CVPR 2020. <https://arxiv.org/abs/1911.04252>
- Yarowsky, "Unsupervised word sense disambiguation rivaling supervised methods", ACL 1995. Self-training, early. <https://doi.org/10.3115/981658.981684>
- Shumailov et al., "AI models collapse when trained on recursively generated data", *Nature* 631, 2024. <https://doi.org/10.1038/s41586-024-07566-y>
- Shenfeld, Pari and Agrawal, "RL's razor: why online reinforcement learning forgets less", 2025. <https://arxiv.org/abs/2509.04259>
- Yang et al., "Self-distillation bridges distribution gap in language model fine-tuning", 2024. <https://arxiv.org/abs/2402.13669>
- Almeida, Gómez Hidalgo and Yamakami, "Contributions to the study of SMS spam filtering: new collection and results", DocEng 2011. The SMS Spam Collection. <https://doi.org/10.1145/2034691.2034742>
