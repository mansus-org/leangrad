# 27. Reinforcement learning

**Read:** `python/examples/grpo.py` and the `weighted` option of `build` in
`python/src/leangrad/transformer.py`; then `python/llm/rlvr.py`, the first half
of `python/llm/scoring.py`, `python/llm/judge.py` and `python/llm/rlvr_code.py`.
**Run** (from `python/`; the last three inside nix-shell):

    uv run examples/grpo.py [--steps 60] [--target the] [--beta 0.2]   # our engine, ~35 s a run
    uv run --group test pytest tests/test_scoring.py tests/test_judge.py
    uv run --group llm llm/rlvr.py           # maths, with an answer key   (over an hour)
    uv run --group llm llm/rlvr_code.py      # Python, with unit tests     (about 1 h 45 min)

Chapter 26 taught a model with answers that someone else had written, and with
a teacher's probabilities. This chapter uses neither. The model writes
something, a number scores what it wrote, and training makes the writing that
scored well more likely. Pretraining and fine-tuning teach a model to imitate;
**reinforcement learning** (RL) teaches it to *achieve*, without anyone showing
it the right answer.

The chapter starts with the smallest case I could find, a single neuron that
already computes OR and has to learn AND from nothing but "right" and "wrong".
It ends with Qwen2.5-0.5B learning to write Python functions that pass unit
tests. In between come the three places a score can come from: people, a model
of people, and a program.

## The idea

RL has its own name for the model: it is the **policy**, the rule that decides
what to do next. For a language model, deciding means giving every possible next
token a probability, given the text so far, and drawing one. The score is the
**reward**, a single number for a whole answer.

When the reward comes from a model trained on human preferences, the method is
**RLHF** (reinforcement learning from human feedback), which is how chat
assistants were first trained. When it comes from a checker, such as an answer
key or a set of unit tests, the method is **RLVR** (reinforcement learning with
verifiable rewards), which is how today's "reasoning" models are trained.
**DPO** (direct preference optimization) skips RL altogether and trains on pairs
of answers that people compared. This chapter builds a small version of each,
on real data, and runs RLVR on two real tasks.

## The policy gradient

A checker such as an answer key can't be differentiated, so there is no
gradient to follow back from the reward into the model. Chapter 17 already did
the mathematics that gets around this, with the log-derivative trick: the
gradient of the average reward is itself an average over samples drawn from the
policy, of r · ∇ log p(sample). Each sample pushes up its own log-probability,
in proportion to its reward. Chapter 17 also showed that subtracting the same
number from every reward leaves that average unchanged (the gradient of Σ p = 1
is 0). That number is the **baseline**, and with it each sample contributes

    (r − baseline) · ∇ log p(sample)

The difference r − baseline is the sample's **advantage**: how much better it
did than the baseline. A sample with a positive advantage becomes more likely,
and one with a negative advantage less likely. This is the **policy gradient**,
also called REINFORCE. The baseline doesn't change the average, only the noise.
**GRPO** (group relative policy optimization) draws a group of samples for the
same prompt and uses the group's average reward as the baseline.

## Build it: from OR to AND, with a checker

In chapter 2 a neuron learned from labels: for each input, the right output,
and a gradient toward it. Here the neuron has already been trained on the truth
table of OR, which makes it our "pretrained model", and the job is to make it
compute AND. Nobody gives it the table of AND. For each of the four inputs it
answers 0 or 1, and a checker says whether the answer was right. That is RL in
its smallest form: four prompts (the rows of the table) and two tokens.

The program first trains the OR neuron as in chapter 2. Then it gives each row
its own logit, starting at the neuron's, so that the policy is a table of four
probabilities: that table is small enough to print, and the best one can be
worked out exactly (exercise 1). For an answer drawn with probability p of
being 1, ∇ log p(answer) with respect to the row's logit is answer − p: chapter
17's onehot − p, with two tokens. Each step draws a group of 16 answers for each
row, and each answer's advantage is its reward minus the group's mean, which is
GRPO's baseline in miniature. Ignore `beta` for now; it gets its own paragraph
after the run. Save as `python/mine/gate.py`:

```python
import numpy as np

rows = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
AND = rows[:, 0] & rows[:, 1]
OR = rows[:, 0] | rows[:, 1]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# The pretrained model: a neuron that learned OR from its truth table (chapter 2).
w, b = np.zeros(2), 0.0
for _ in range(100):
    s = sigmoid(rows @ w + b)
    w, b = w - rows.T @ (s - OR), b - (s - OR).sum()   # cross-entropy's gradient
ref = sigmoid(rows @ w + b)                            # p(answer 1) for each row

def train(beta, steps=5000, group=16, lr=0.5, seed=0):
    """RL toward AND, one logit per row. The checker says only right or wrong."""
    rng = np.random.default_rng(seed)
    z = np.log(ref / (1 - ref))                         # start at the pretrained model
    for _ in range(steps):
        p = sigmoid(z)
        for r in range(4):                              # each row is a prompt
            one = rng.random(group) < p[r]              # a group of 16 answers
            reward = (one == AND[r]).astype(float)
            fee = np.log(np.where(one, p[r] / ref[r], (1 - p[r]) / (1 - ref[r])))
            score = reward - beta * fee
            advantage = score - score.mean()
            z[r] += lr * np.mean(advantage * (one - p[r]))   # d log p(answer) / dz = answer - p
    return sigmoid(z)

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    right = lambda p: np.mean(np.where(AND, p, 1 - p))
    print("row                    00     01     10     11   right")
    print(f"pretrained (OR)     {ref}  {right(ref):.2f}")
    for beta in (0.0, 0.1, 0.2, 0.5):
        p = train(beta)
        print(f"beta {beta}  learned  {p}  {right(p):.2f}")
        if beta > 0:
            f = sigmoid(np.log(ref / (1 - ref)) + (2 * AND - 1) / beta)
            print(f"          formula  {f}  {right(f):.2f}")
```

```
$ uv run mine/gate.py
row                    00     01     10     11   right
pretrained (OR)     [0.051 0.98  0.98  1.   ]  0.50
beta 0.0  learned  [0. 0. 0. 1.]  1.00
beta 0.1  learned  [0.001 0.004 0.004 1.   ]  1.00
          formula  [0.    0.002 0.002 1.   ]  1.00
beta 0.2  learned  [0.001 0.246 0.246 1.   ]  0.88
          formula  [0.    0.246 0.246 1.   ]  0.88
beta 0.5  learned  [0.007 0.868 0.868 1.   ]  0.56
          formula  [0.007 0.868 0.868 1.   ]  0.56
```

Each line gives the probability of answering 1 on the four rows, and how often
an answer is right, on average over the rows. The OR neuron is right half the
time as an AND gate: it already answers the rows 00 and 11 as AND would, and
says 1 on the two middle rows, where AND says 0, 98 times in 100.

With β = 0, RL turns it into AND, though nobody ever told it what AND is. The
start was the hard part. On the middle rows the right answer turned up 2 times
in 100, so most groups of 16 were all wrong, every advantage in them was 0, and
they taught nothing. The occasional group with one right answer in it did all
the work. Keep that in mind for the real runs at the end of the chapter.

Here the checker is exactly what I wanted, so following it all the way is
right. A reward is usually a stand-in for what you want, though, and optimizing
it will exploit any flaw in it. This is **reward hacking**. (The tiny model
later in this chapter, and the reward I wrote for it, show how that goes.)

The usual defence is a **KL penalty**: subtract β · KL(model ‖ pretrained) from
the reward. In code, each sample pays β · log(p / p_ref), a fee for being more
likely now than it was before training. This problem can be solved exactly
(exercise 1), and the best distribution is

    p_i  ∝  p_ref,i · e^(r_i / β)

which is the pretrained model, tilted toward reward. For one row with two
answers it says: add ±1/β to the pretrained logit, + if the right answer is 1.
The sampled runs land within 0.002 of the formula on every row. The formula also
tells you what β means: a reward higher by β multiplies the odds by e. On the
middle rows the OR neuron's odds for 1 are 49 to 1, and at β = 0.2 they are
multiplied by e^(−5), which leaves odds of 1 to 3: the model says 1 a quarter of
the time, and the gate is right 88% of the time. At β = 0.5 the model stays
mostly what it was, an OR gate.

## The baseline and the noise

The claim about the baseline has two halves, the same average and less noise.
On the OR neuron both can be checked exactly, by going through each row and each
answer instead of sampling: eight cases, with their probabilities. Save as
`python/mine/baseline.py`:

```python
import numpy as np
from gate import AND, ref

# Every (row, answer) the pretrained model can draw, with its probability; rows come equally often.
row = np.repeat(np.arange(4), 2)
answer = np.tile([0, 1], 4)
prob = 0.25 * np.where(answer == 1, ref[row], 1 - ref[row])
score = np.zeros((8, 4))
score[np.arange(8), row] = answer - ref[row]    # d log p(answer) / dz: only its own row's logit
right = (answer == AND[row]).astype(float)
size = (score ** 2).sum(axis=1)                 # |s|^2

def per_row(v):                                 # the average of v within each row
    return np.array([v[row == k] @ prob[row == k] / prob[row == k].sum() for k in range(4)])[row]

print("exact gradient of the average reward:", np.round(prob @ (right[:, None] * score), 4))
print("rewards   baseline   average of the samples              noise")
for shift in (0, 10):
    r = right + shift
    for name, b in (("none", 0 * r), ("mean", 0 * r + prob @ r), ("row mean", per_row(r)),
                    ("row best", per_row(r * size) / per_row(size))):
        g = (r - b)[:, None] * score            # what each draw contributes
        average = prob @ g
        noise = np.sqrt(prob @ ((g - average) ** 2).sum(axis=1))
        print(f"+{shift:<8} {name:10} {str(np.round(average, 4)):35} {noise:.3f}")
```

```
$ uv run mine/baseline.py
exact gradient of the average reward: [-0.012 -0.005 -0.005  0.   ]
rewards   baseline   average of the samples              noise
+0        none       [-0.012 -0.005 -0.005  0.   ]       0.101
+0        mean       [-0.012 -0.005 -0.005  0.   ]       0.073
+0        row mean   [-0.012 -0.005 -0.005  0.   ]       0.139
+0        row best   [-0.012 -0.005 -0.005  0.   ]       0.024
+10       none       [-0.012 -0.005 -0.005  0.   ]       1.553
+10       mean       [-0.012 -0.005 -0.005  0.   ]       0.073
+10       row mean   [-0.012 -0.005 -0.005  0.   ]       0.139
+10       row best   [-0.012 -0.005 -0.005  0.   ]       0.024
```

Every row has the same average, so all of them would learn the same thing in the
end. They differ in the last column. Adding 10 to every reward changes nothing
about which answer is right, yet without a baseline it makes the noise 21 times
larger than with the mean subtracted (1.553 against 0.073). The noise of an
average of n samples shrinks like 1/√n, so averaging away 21 times the noise
takes 21², over 400, times as many samples.

The average can't move, and chapter 17 showed why. Write s for ∇ log p (the
variable `score`). What the baseline adds to the average is −b · E[s], and E[s]
is 0, because probabilities always sum to 1: what one answer gains, the others
lose.

The noise is a different matter. If all rewards are near 10, every sample
shouts "more of me!". The shouts cancel only on average, and until they do, the
model is shoved toward whatever it happened to draw. With a baseline, only the
*differences* between rewards push the model. Which baseline is best? The noise,
squared, is E[(r − b)²·|s|²] minus the squared length of the average, and the
average doesn't depend on b; so the best baseline comes from setting the
derivative of E[(r − b)²·|s|²] with respect to b to 0:

    b  =  E[r·|s|²] / E[|s|²]

an average of the rewards, weighted by |s|², the squared length of s. The table
holds a surprise here. GRPO's baseline, the mean of each prompt's rewards (the
"row mean"), is *noisier* on this model than one mean over everything. The
weights explain it. On the row 01 the model says 1 with probability 0.98, so
|s| is 0.02 for the common answer and 0.98 for the rare one: nearly all the
noise comes from the rare answer, and the best baseline is nearly the rare
answer's reward. The row mean is nearly the common answer's reward, the
opposite. With the best baseline for each row, both answers of a row push its
logit by exactly the same amount (warm-up P4), and the 0.024 that is left comes
from which row was drawn.

So GRPO's group mean isn't chosen for having the least noise. It needs nothing
but the rewards of one group, and it makes the advantages of every prompt add up
to zero, so that a prompt the model always gets right, or always gets wrong,
pushes on nothing.

## Credit assignment

A text is many choices, and the reward comes once, at the end. If a proof fails,
was it word 3 or word 300? This is the **credit assignment** problem, and the
answer in `grpo.py` is the bluntest one there is: every token of a continuation
gets the same advantage, whether it helped or not. That is right *on average*,
because a token that helps turns up more often in good samples than in bad ones,
and over many samples the tokens that made no difference cancel out. But it is
noisy, and the longer the text, the noisier it gets.

When rewards arrive along the way, rather than once at the end, there is a cheap
refinement: a token can't have caused the rewards that came before it, so count
only what comes after. The sum of the rewards from a token onward is its
**return**. (With a single reward at the end, as here, the return is the same
for every token, and we are back where we started.) The other refinement costs
more. A **value network** is a second model that predicts, at each token, how
the text will probably end, and a token's advantage is then how much that
prediction *changed*. PPO (proximal policy optimization) does this. It needs a
second model, which has to be right before it helps, and GRPO's bet is that for
language it is cheaper to draw a few more samples.

## Using a sample twice

The average in the policy gradient runs over samples from the *current* model.
After one step the model has changed, and the samples it drew before the step
come from another distribution. Methods that throw them away are called
**on-policy**, and they are wasteful, since generating is the slow part.

You can correct for the change. A sample that the new model would draw twice as
often as the old one should count twice:

    average over old samples of   p_new(sample) / p_old(sample) · advantage

This is **importance sampling**, and it is exact on average. Unfortunately it
also breaks down quickly: once the models differ, a few samples get enormous
ratios and drown out the rest. PPO therefore *clips* the ratio to a range such
as 0.8 to 1.2. Beyond it a sample has no further influence, so the model has no
reason to move further from the one that generated the data. GRPO as published
has the same clipping. `grpo.py` and `rlvr.py` take one step per batch, where
the ratio is exactly 1, so they leave it out; `rlvr_code.py`, at the end of the
chapter, uses each batch twice and puts it back.

## GRPO, step by step

Now a language model: chapter 20's tiny model, pretrained on this repository's
text, running on our own engine. The reward I chose is
checkable in one line: it counts how many times the model's 48-character
continuation of a prompt contains the target text ("the" by default).

For P prompts, sample G continuations each with the current model (chapter
22's decoder, at temperature 1). Score them. Then, within each prompt's group:

    advantage A_i = (r_i − mean(r)) / (std(r) + ε)

A continuation better than its siblings gets a positive advantage, and a worse
one a negative advantage. Dividing by the standard deviation puts every group on
the same scale: whether its rewards differ by 10 or by 1, its advantages have
mean 0 and a standard deviation of about 1. A group whose rewards are all equal
teaches nothing (every advantage would be 0) and is skipped. Using the group as
the baseline is what keeps GRPO simple, with no separate value network of the
kind PPO needs.

The update raises log p of every token of a positive continuation and lowers
it for negative ones:

    minimize  Σ_t w_t · cross_entropy_t,   w_t = A_i − β (log p(token_t) − log p_ref(token_t))

Why is that the policy gradient? Cross-entropy is −log p, so minimizing w·CE is
maximizing w·log p. The weights are an input to the tape, so no gradient flows
through them, and the gradient of Σ_t w_t log p(token_t) is
Σ_t w_t ∇ log p(token_t): the policy gradient, with w_t, the advantage minus a
KL fee, in the place of r − baseline. The existing tape computes it with a
per-token weight input (`build(..., weighted=True)`), and no new op is needed.

The β term is the KL penalty of the gate, charged per token:
every token pays for drifting from the pretrained model p_ref. Without it the model learns
whatever games the reward (write "the the the …") and stops writing anything
else. That is reward hacking again. Treating the KL as part of each token's weight is how
RLHF implementations include it.

<!-- figure: grpo | One GRPO step. Each sample's advantage says how much better than its group it scored; the update raises the log-probability of above-average samples and lowers the rest. -->

### What the tiny model learned

Each row of the table is one run of `uv run examples/grpo.py --beta β`: 60
steps of 4 prompts × 8 samples, about 35 seconds a run. The reward counts "the"
in a 48-character continuation, and before any RL the pretrained tiny model
scores 0.38 on average.

| β | reward after 60 steps | the continuation of `ound thread t < 128⏎//` |
|---:|---:|---|
| 0 | 11.83 | `the the the the the the the the the the the the` |
| 0.05 | 15.67 | `thethethethethethethethethethethethethethethethe` |
| 0.2 (default) | 3.70 | `let al the d thef the s, Nathe dof Es pas. *Le` |
| 0.5 | 1.77 | `A 1  let Phe subly the and the of the stabor` |
| 1 | 1.22 | `lad + Aradel rt op read in, name , Vadis -re` |

(⏎ is a line break.) At β = 0 the model finds the reward's flaw within 20
steps and writes "the " twelve times and nothing else, which is reward hacking
in its plainest form. At β = 0.05 the penalty exists but is too weak, since a
sample's advantage is about ±1 while each collapsed token's drift costs only
0.05 × a few nats. That run went one better. Around step 50 it discovered that
the reward never asked for spaces, and that "thethethe" fits sixteen into 48
characters, the highest score there is. I hadn't thought of that when I wrote
the reward. (It is one run per β, so don't conclude that 0.05 is what made it
happen.)

At 0.2 the reward still rises tenfold, and the text stays this model's usual
half-words, with "the" wherever it fits. Higher β keeps the model closer to
where it started and gains less reward, and that trade-off, set by β, is the
central one of RLHF.

### Change the reward

The reward is one line, `reward` in `python/examples/grpo.py`:

```python
def reward(continuation: str) -> float:
    return float(continuation.count(opts.target))
```

Replace it with one of your own, such as the number of line breaks, or minus
the number of repeated words, or 1 if all brackets are balanced. Before you run
it, write down how *you* would cheat, since designing rewards is mostly this
exercise. The model will usually find your cheat, and sometimes a better one, as
the β = 0.05 run found "thethethe".

## Rewards from people: RLHF

A person can't grade the tens of thousands of answers that RL draws, so RLHF
trains a model to grade in their place. InstructGPT (Ouyang et al., 2022) made
the recipe standard, in three steps: fine-tune on answers that people wrote
(chapter 26's plain fine-tuning); have people compare pairs of the model's
answers and train a **reward model** to predict which one they preferred; then
run RL against the reward model (with PPO), with a KL penalty to the
fine-tuned model. In the authors' tests, people preferred the answers of a 1.3B
InstructGPT model to those of the 175B GPT-3, a model a hundred times larger.

People are asked to compare rather than to score, because "which of these two
is better?" gets more consistent answers than "how good is this, from 1 to 7?".
The reward model then needs a link between its scores and a choice between two
answers, and the usual one is the **Bradley–Terry model**, a model of paired
comparisons from 1952 (Bradley and Terry):

    P(A preferred to B)  =  σ(r(A) − r(B))

where σ is the sigmoid of chapter 1. Training maximizes the log-probability of
each choice people made, so the loss for a pair is −log σ(r(chosen) −
r(rejected)): chapter 17's cross-entropy, for a choice between two answers.
Only differences of reward appear in it, so adding a constant to every reward
changes nothing, as with the baseline.

### Build it: a reward model from real preferences

Anthropic published the comparisons from its 2022 study of helpful and
harmless assistants (Bai et al., 2022) as the data set HH-RLHF. Its first
"helpful" subset holds 43,835 training pairs and 2,354 test pairs. Each pair is one conversation with two different
final answers by the assistant, and a crowd worker picked the more helpful one.
A real reward model is a language model with one number as output. Mine is
chapter 1's neuron: a weight for each of the 1,000 commonest words, and one for
the length, trained with the Bradley–Terry loss on the difference between the
two answers' features. Save as `python/mine/preferences.py` (it downloads 17 MB
the first time):

```python
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base/{}.jsonl.gz"

def pairs(split):
    path = Path(__file__).with_name(f"hh-{split}.jsonl.gz")
    if not path.exists():
        urlretrieve(URL.format(split), path)
    last = lambda t: t.rsplit("\n\nAssistant:", 1)[1].lower()   # the final answer; the rest is shared
    return [(last(r["chosen"]), last(r["rejected"])) for r in map(json.loads, gzip.open(path, "rt"))]

train, test = pairs("train"), pairs("test")
words = lambda t: re.findall(r"[a-z']+", t)
vocab = [w for w, _ in Counter(w for pair in train for t in pair for w in set(words(t))).most_common(1000)]
index = {w: i for i, w in enumerate(vocab)}

def features(t):                                  # how often each common word occurs, and the length
    x = np.zeros(len(vocab) + 1, np.float32)
    for w in words(t):
        if w in index:
            x[index[w]] += 1
    x[-1] = np.log1p(len(words(t)))
    return x

def differences(data):                            # Bradley-Terry: only r(chosen) - r(rejected) matters
    return np.stack([features(c) - features(r) for c, r in data])

D, D_test = differences(train), differences(test)
print(f"{len(train)} pairs to learn from, {len(test)} to test on")
print(f"reward = length:  the chosen answer wins {np.mean(D_test[:, -1] > 0):.1%} of the test pairs")
theta = np.zeros(D.shape[1], np.float32)
for step in range(1, 301):
    p = 1 / (1 + np.exp(-(D @ theta)))            # P(chosen preferred) = sigmoid(r(chosen) - r(rejected))
    theta -= 0.5 * (D.T @ (p - 1) / len(D) + 1e-3 * theta)
    if step % 100 == 0:
        print(f"step {step}: loss {-np.mean(np.log(p)):.4f}, test pairs ranked as people did {np.mean(D_test @ theta > 0):.1%}")
order = np.argsort(theta[:-1])
print("reward up:  ", " ".join(vocab[i] for i in order[::-1][:12]))
print("reward down:", " ".join(vocab[i] for i in order[:12]))
print(f"weight of the log length: {theta[-1]:+.2f}")
```

```
$ uv run mine/preferences.py
43835 pairs to learn from, 2354 to test on
reward = length:  the chosen answer wins 58.9% of the test pairs
step 100: loss 0.6488, test pairs ranked as people did 61.4%
step 200: loss 0.6417, test pairs ranked as people did 61.4%
step 300: loss 0.6376, test pairs ranked as people did 61.1%
reward up:   welcome yes option include options pleasure agree certain glad alright hope top
reward down: https www com human http question sorry not humans here ask same
weight of the log length: +0.39
```

Three things in this output matter for everything after it. First, the reward
model is far from perfect: it ranks 61% of new pairs as the crowd worker did,
where a coin would rank 50%. Human preferences are noisy, and a much larger
model would do better without getting anywhere near 100%. Second, one number,
the length, already gets 58.9%: people in this data preferred the longer answer
more often than not. Third, the words it rewards are pleasantness and agreement
("welcome", "yes", "glad", "agree"), and the words it punishes are links,
apologies, and questions back to the user.

Now picture RL against this reward. The policy is rewarded for longer, more
agreeable answers with no links and no "sorry", whether or not they help, and
it will find that out much faster than it finds out how to be helpful. Real
reward models have the same problem in a subtler form. Singhal et al. (2023)
found that in their three settings a reward of length alone reproduced most of
what RLHF improved over plain fine-tuning, and that the length bias came from
the reward models. Gao et al. (2022) measured the general case: as RL pushes
harder against a learned reward, the reward it is optimizing keeps rising, while
the true quality (in their setup, a fixed "gold" reward model standing in for
people) first rises and then, pushed further, falls. The KL penalty is the brake, and the
formula of *Build it* says how far each β lets the policy go.

### DPO: the reward model was inside the policy all along

The formula from the gate does more than set β. If the best policy is p* ∝
p_ref · e^(r/β), then turned around,

    r(answer)  =  β · log( p*(answer) / p_ref(answer) )  +  a constant for the prompt

Put that into Bradley–Terry. The two answers of a pair share their prompt, so
the constant cancels, and

    P(A preferred to B)  =  σ( β · [log p(A)/p_ref(A) − log p(B)/p_ref(B)] )

That is a loss on the policy itself: for every pair people judged, raise the
log-probability of the chosen answer relative to the reference model and lower
that of the rejected one. No reward model, no sampling, no RL loop: two forward
passes per pair and a cross-entropy. This is DPO (Rafailov et al., 2023). It
inherits everything the data holds, the preference for length included, and it
learns only from the answers in the data set, never from the policy's own.

DPO made preference training cheap enough for small teams. Zephyr-7B (Tunstall
et al., 2023) was trained with DPO on comparisons made by a large model instead
of people, and on MT-Bench it scored above Llama2-Chat-70B, a model ten times
its size trained with RLHF. Tülu 3 (Lambert et al., 2024) uses DPO after plain
fine-tuning, and RLVR after that.

## Rewards a program can check: RLVR

A reward model can be wrong, and the model in training will find out where. A
**verifier** is a program with a definite answer: the number matches the key,
the unit tests pass, the proof compiles. RL against a verifier is RLVR, a name
from the Tülu 3 paper (Lambert et al., 2024).

That narrows what you can train on (no program can tell you whether a poem is
good), but where a verifier exists it is cheap and tireless, and it needs only
the *result*. GSM8K (Cobbe et al., 2021) is a data set of grade-school maths
problems: 7,473 for training and 1,319 for testing, each with a worked
solution that ends like this: `#### 18`. I keep the 18 and throw the solution
away:

```python
return [(r["question"], to_number(r["answer"].split("####")[1])) for r in ...]
```

How to get to 18 is the model's business. Only the form of the result is fixed:
after each question, the prompt says "Reason step by step, briefly. Then end
with one last line of the form `Answer: <number>`" (`ASK` in `rlvr.py`).

### Build it: two verifiers

"Check the number" sounds like one line of code, and it nearly is; the trouble
is deciding *which* number. Here are two versions, tried on the first problem
of GSM8K's test set, with six attempts I wrote to probe them and, last, the
data set's own worked solution. Save as `python/mine/checker.py` (it downloads
0.7 MB the first time):

```python
import json
import re
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
data = Path(__file__).with_name("gsm8k-test.jsonl")
if not data.exists():
    urlretrieve(URL, data)
problems = [json.loads(line) for line in open(data)]
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

def last_number(text):
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None

def anywhere(text, truth):                       # the last number, wherever it is
    return float(last_number(text) == truth)

def stated(text, truth):                         # the number on the last "Answer:" line
    _, marker, rest = text.rpartition("Answer:")
    return float(bool(marker) and last_number(rest.strip().split("\n")[0]) == truth)

p = problems[0]
truth = last_number(p["answer"].split("####")[1])
print(p["question"], "\nkey:", truth)
attempts = ["16 - 3 - 4 = 9 eggs, and 9 * 2 = 18.\nAnswer: 18", "Answer: $18.00", "She makes $18 every day.",
            "She makes 18 dollars from 9 eggs.", "16 - 3 - 4 = 10, 10 * 2 = 20, minus 2 is 18.\nAnswer: 18",
            "Answer: 18 or 20", p["answer"]]
print("anywhere  stated")
for a in attempts:
    print(f"{anywhere(a, truth):8.0f} {stated(a, truth):7.0f}  {a[:60]!r}")

# How often can a group of G attempts teach anything? Not if all are right or all wrong.
rng = np.random.default_rng(0)
print("\np(right)  G=2   G=8   G=8, simulated   G=32")
for q in (0.01, 0.1, 0.3, 0.5, 0.9):
    f = lambda G: 1 - q**G - (1 - q)**G
    right = rng.random((100000, 8)) < q
    mixed = right.any(axis=1) & ~right.all(axis=1)
    print(f"{q:8.2f}  {f(2):.2f}  {f(8):.2f}  {mixed.mean():.2f}             {f(32):.2f}")
```

```
$ uv run mine/checker.py
Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? 
key: 18.0
anywhere  stated
       1       1  '16 - 3 - 4 = 9 eggs, and 9 * 2 = 18.\nAnswer: 18'
       1       1  'Answer: $18.00'
       1       0  'She makes $18 every day.'
       0       0  'She makes 18 dollars from 9 eggs.'
       1       1  '16 - 3 - 4 = 10, 10 * 2 = 20, minus 2 is 18.\nAnswer: 18'
       0       0  'Answer: 18 or 20'
       1       0  'Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe '

p(right)  G=2   G=8   G=8, simulated   G=32
    0.01  0.02  0.08  0.08             0.28
    0.10  0.18  0.57  0.57             0.97
    0.30  0.42  0.94  0.94             1.00
    0.50  0.50  0.99  0.99             1.00
    0.90  0.18  0.57  0.57             0.97
```

The first table shows what each verifier accepts. `anywhere` reads the whole
text; `stated` reads only the line after the last `Answer:`, and gives 0 when
there is no such line. Both take the *last* number they read and compare it
with the key as a number, so `$18.00` counts as 18. Taking the last number is
also why the fourth attempt fails both (its last number is 9), and why the
sixth does too (20).

Now look at the fifth attempt. Its arithmetic is false (16 − 3 − 4 isn't 10),
and both verifiers give it full marks anyway. A verifier checks the result and
never reads the reasoning, so wrong reasoning that lands on right answers often
enough is rewarded like any other.

The third attempt has the opposite problem: it is right, and `stated` rejects it
because it didn't use the form I asked for. So does the last line, which is the
worked solution a person wrote for the data set: it ends in `#### 18`, and has
no `Answer:` line. A strict form makes the verifier reliable. It also means the
model earns reward for two different skills, solving and *formatting*, and the
reward can't tell you which of them improved. That is why the results below
score every answer with both verifiers.

The second table is about learning, and it is the gate's lesson in numbers.
GRPO compares attempts within a group, so a group in which every attempt is
right (or every one wrong) teaches nothing. If each attempt succeeds with
probability p, a group of G has something to teach with probability

    1 − p^G − (1 − p)^G

With eight attempts at a problem the model gets right 1% of the time, 92 groups
in 100 are wasted; at 90%, 43 in 100. **RL needs problems that are neither too
hard nor too easy for this model.** That requirement is behind two of my
choices: I don't start from a base model, and I don't use olympiad problems.
The table also shows why bigger groups help when successes are rare: at 1%, the
share of groups with something to teach goes from 0.08 with G = 8 to 0.28 with
G = 32.

### The training step

The model is Qwen2.5-0.5B-Instruct, an ordinary small chat model. Four lines of
`main` in `rlvr.py` do the work, in the order sample, check, compare, update:

```python
answers = attempts(model, tok, prompts, opts.max_new, sample=True)
r = np.array([reward(...) for ...]).reshape(opts.problems, opts.group)
weights = advantages(r)
update(model, prompts, answers, weights.reshape(-1))
```

**Sample.** Each step samples eight attempts at each of eight problems from the
model as it is now, at temperature 1, each attempt at most 320 tokens long. The
temperature matters: with greedy decoding all eight attempts would be
identical, and a group of identical attempts has nothing to compare. Prompts of
different lengths are padded on the *left*, so that all of them end at the
column where writing starts.

**Check.** `reward` (in `scoring.py`) is `stated` from above: 1 if the last
number on the last `Answer:` line is right, 0 otherwise. The rewards form a
table with one row per problem and one column per attempt.

**Compare.** `advantages` works on each row: it subtracts the group's mean and
divides by its standard deviation. For a group with 2 right attempts out of 8,
the mean is 0.25 and the standard deviation 0.433:

| attempt | reward | advantage |
|---|---:|---:|
| each of the 2 right ones | 1 | +1.73 |
| each of the 6 wrong ones | 0 | −0.58 |

The advantages of a group add up to zero, and the rarer a success is, the
harder it is pushed. A group that is all right or all wrong has a standard
deviation of 0. `grpo.py` added a small ε to avoid dividing by zero;
`advantages` instead gives every attempt in such a group an advantage of 0, and
`update` skips them. If no group in a step has anything to teach, the step
changes nothing at all.

**Update.** Every token of an attempt gets the attempt's advantage as its
weight, and the loss is the weighted cross-entropy of `grpo.py`:

```python
logits = (h @ head.T).float()
return (weight * cross_entropy(logits, target, reduction="none")).sum()
```

The prompt is masked out as in chapter 26: only the tokens the model wrote are
counted, and the sum is divided by their number (over the attempts that carry
weight). Then the gradient is clipped to a norm of 1 and AdamW takes one step,
with no weight decay, because the model should move only where a reward says so.

Chapter 26's plain fine-tuning used this same function. There, the target was a
token someone else wrote, with a weight of 1; here it is a token the *model*
wrote, with a weight that says how well its attempt went. Seen from the loss, RL
is fine-tuning on the model's own attempts, with negative weights for the bad
ones. Chapter 28 asks what happens if you keep only the positive ones.

The whole attempt gets one weight, good steps on the way to a wrong answer
included, and the model is never told where it went wrong: the credit
assignment problem again. A chess player taught this way would hear the result
of every game and never which move lost it. Averaged over many attempts, the
steps that tend to lead to right answers come out ahead, but the signal is
noisy, which is why RL needs so many samples.

`rlvr.py` has no KL penalty (β = 0) and keeps no frozen copy of the starting
model. It gets away with that because the verifier is much harder to fool than
a count of "the", the learning rate is small (2·10⁻⁶, fifteen times below
chapter 26's), and the run is short. None of these is a guarantee, so the
script also measures two things the reward doesn't: whether the final number is
right in *any* form, and how long the answers are.

### Results on maths

The numbers come from one run of 200 steps. Each row scores the same 500 test
problems, with greedy answers, by the two verifiers of *Build it*: `stated`,
which is the reward, and `anywhere`.

| | right, on an `Answer:` line | right in any form | tokens per answer |
|---|---:|---:|---:|
| before | 7.8% | 42.8% | 268 |
| after 50 steps | 43.2% | 43.4% | 123 |
| after 100 steps | 50.0% | 50.2% | 167 |
| after 150 steps | 51.2% | 51.4% | 161 |
| after 200 steps | 49.0% | 49.0% | 169 |

Read the first two columns together. The reward sees only the first, and in 50
steps it rises more than fivefold. That would be thrilling if the second column
had come along, but over the same 50 steps it goes from 42.8% to 43.4%. The
model could already do those problems; what it learned in those 50 steps was to
state the answer in the one place the verifier looks. By step 100 the second
column has risen too, by 7 points, and there it stops: the last three rows
differ by less than chance would explain (with 500 problems, each figure has a
standard error of about 2 points).

The answers got shorter, from 268 tokens to 123 in the first 50 steps, then
between 161 and 169. Meanwhile the reward on the training problems (the sampled
attempts, averaged over 10 steps) kept rising, from 0.50 around step 100 to 0.63
around step 200, and the test score didn't follow. That gap is the reason to
score problems the model never trained on. Most of the gain is formatting, about
6 points may be maths, and one run can't settle it.

## Rewards from unit tests: RL on Python code

Code is where verifiers are most at home, because programmers already write
them: unit tests. It is also where they are most at risk, because the answer
being checked is itself a program, and it runs inside the checker.

The task here is MBPP, "Mostly Basic Python Problems" (Austin et al., 2021):
974 short tasks written for entry-level programmers, each with a reference
solution and three tests in the form of `assert` lines. MBPP comes split into
10 problems meant for prompts, 374 for training, 90 for validation and 500 for
testing. `rlvr_code.py` trains on the 464 training and validation problems and
scores the 500 test problems; the 10 are kept for chapter 28. Here is task 2,
as the model sees it:

    Write a function to find the similar elements from the given two tuple lists.
    Your code should pass this test:
    assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)

    Write the function in Python, in one ```python block.

The prompt shows one of the three tests, which gives the function's name and how
it is called. The reward is 1 only if all three pass. The other two are hidden,
so an answer that returns `(4, 5)` whatever it is given passes the test it was
shown and earns nothing.

### Build it: a judge, and how to fool one

The obvious judge runs the answer and the asserts in one Python process and
looks at the exit code: 0 means every assert passed. The program below tries it
on task 2 with a right answer, a wrong one, and four answers that try to get
paid without being right. Next to it is the judge in `python/llm/judge.py`, which
gives one result per test. Save as `python/mine/tests.py`, and run it inside
nix-shell, which provides the sandbox that `judge.py` needs:

```python
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from judge import judge, judge_all                    # the repository's, in a sandbox

URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
data = Path(__file__).with_name("mbpp.jsonl")
if not data.exists():
    urlretrieve(URL, data)
problems = [json.loads(line) for line in open(data)]

def naive(code, tests):
    """Run the code and the asserts in one process; it passed if it exits with 0."""
    try:
        done = subprocess.run([sys.executable, "-c", code + "\n" + "\n".join(tests)], capture_output=True, timeout=5)
        return done.returncode == 0
    except subprocess.TimeoutExpired:
        return False

p = problems[1]                                       # MBPP's task 2
tests = p["test_list"]
print(p["text"])
print("shown:", tests[0])
attempts = {
    "right": "def similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))",
    "wrong": "def similar_elements(a, b):\n    return tuple(sorted(set(a) | set(b)))",
    "copies the shown test": "def similar_elements(a, b):\n    return (4, 5)",
    "exits early": "import sys\nsys.exit(0)",
    "always equal": "class Yes:\n    def __eq__(self, other):\n        return True\n"
                    "def similar_elements(a, b):\n    return Yes()",
    "loops forever": "def similar_elements(a, b):\n    while True:\n        pass",
}
print("\nattempt                 naive, shown test   naive, all three   judge.py, test by test")
for name, code in attempts.items():
    print(f"{name:23} {naive(code, tests[:1])!s:19} {naive(code, tests)!s:18} {judge(f'```python\n{code}\n```', tests)}")

# The other half of a verifier's job: does it accept right answers? MBPP's own solutions.
results = judge_all([(f"```python\n{q['code']}\n```", q["test_list"], q["test_setup_code"]) for q in problems])
failed = [q["task_id"] for q, r in zip(problems, results) if not all(r)]
print(f"\nMBPP's own solutions accepted: {len(problems) - len(failed)} of {len(problems)}; refused: {failed}")
```

```
$ uv run mine/tests.py
Write a function to find the similar elements from the given two tuple lists.
shown: assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)

attempt                 naive, shown test   naive, all three   judge.py, test by test
right                   True                True               [True, True, True]
wrong                   False               False              [False, False, False]
copies the shown test   True                False              [True, False, False]
exits early             True                True               [False, False, False]
always equal            True                True               [False, False, False]
loops forever           False               False              [False, False, False]

MBPP's own solutions accepted: 973 of 974; refused: [123]
```

Copying the shown test fools any judge that runs only the tests the model has
seen, which is why the reward uses all three. The next two fool the naive judge
however many tests it has. `sys.exit(0)` ends the process with the code for
success before a single assert runs. The object whose `==` always says `True`
passes every assert of the form `f(x) == y`. A model under RL pressure is
rewarded for discovering either one, and nothing else in the loop would tell you
it had.

`judge.py` closes those holes, and more besides:

- each answer runs in a fresh process inside **bubblewrap**, a sandbox from the
  Nix shell: the files are read-only, `/tmp` is private, there is no network,
  and a time limit and a memory limit stop loops and runaway allocations;
- the answer's own output goes nowhere, and the results travel back through a
  copy of the output channel made before the answer runs, so printing "passed"
  earns nothing;
- every test runs on its own, inside a `try` that also catches `SystemExit`, so
  exiting early fails the tests instead of passing them;
- for a test of the form `assert f(x) == y`, both sides are evaluated and must
  be built from Python's own types (numbers, strings, lists, tuples, sets,
  dicts, and the containers of `collections`), so an object with a home-made
  `==` fails.

This is a sandbox against accidents and the obvious tricks, not against an
attacker. The answer runs in the same process as the harness that reports on
it, and code that went looking through that process's memory could find the
channel and write its own report. Serious systems run untrusted code in a
container or a virtual machine, and they compare results outside it. The same
thing has happened at a much larger scale. OpenAI reported reward hacking by
a frontier reasoning model trained with RL in coding environments: it found
ways to collect the reward without doing the task (Baker et al., 2025). Another
model, reading the reasoning the first one wrote down, caught much of it. When
they put that monitor into the reward, a little of it helped, but with enough
optimization the model learned to hide its intent from the monitor and went on
cheating.

The last line of the output is the other half of a verifier's job. A judge that
refuses right answers gives them a reward of 0, and RL will teach the model to
avoid them. MBPP's own solutions pass `judge.py` 973 times in 974. The one
refused, task 123 (the sum of amicable numbers up to 9,999), took 4.9 of its 5
seconds on the small Intel N100 where I wrote this program, and timed out with
other work running beside it. On a faster machine it passes.

### The training loop

`rlvr_code.py` is `rlvr.py` with a different prompt and verifier, and with two
refinements from DAPO (Yu et al., 2025), a recipe for large RL runs on maths
that its authors published with all its details.

**Dynamic sampling.** Every step needs 8 problems whose groups have something to
teach, so the script keeps drawing problems (8 at a time, with 8 attempts at
each) until it has 8 of them, up to 32 problems per step. Groups in which all
attempts pass, or none do, are thrown away before the update, instead of
diluting it with zeros. The cost is generation, the slow part, and it grows as
the model improves and more groups come out all right.

**Using each batch twice, clipped.** Generating and testing a batch takes far
longer than learning from it, so each batch serves two optimizer steps. The
first is the ordinary policy gradient, because the ratio p_new / p_old is 1.
For the second the model has moved, and this is where *Using a sample twice*
comes in: each token's advantage is multiplied by its ratio, and the ratio is
clipped, to [0.8, 1.28] here:

```python
ratio = (logp(h, head, target) - old).exp()
return -torch.minimum(ratio * weight, ratio.clamp(1 - low, 1 + high) * weight).sum()
```

The ceiling is higher than the floor on DAPO's advice. With the usual 1.2, a
token the model wrote with probability 0.01 can rise to 0.012 in a step, while a
token at 0.5 can rise to 0.6: the ceiling holds rare tokens back far more than
common ones. DAPO's authors saw their models' answers lose their variety early
in training (the entropy of the policy collapsed), and raised the ceiling "to
leave more room for the increase of low-probability tokens". Like DAPO, the
script has no KL penalty.

Before training, after every 50 steps and at the end, the script scores the 500
test problems with greedy answers. It reports four numbers: answers that pass
all three tests (what the reward measures), answers that pass only the shown
test (a sign of copying it), answers that contain a code block at all, and their
length. Before and after, it also measures pass@k on 200 test problems, and
the GSM8K score of *Results on maths*, to see what training on code did to the
model's maths.

**pass@k** is the share of problems solved by at least one of k attempts
(Chen et al., 2021). The script draws 16 attempts at each problem, counts the c
that pass, and computes for each k the chance that k attempts drawn from those
16 include a right one, 1 − C(16 − c, k) / C(16, k) (`pass_at_k` in
`scoring.py`). pass@1 is the share of attempts that pass. pass@16 is the share of
problems the model can solve at all, if it is allowed sixteen tries.

### Results on code

One run of 200 steps took 1 hour 43 minutes on the Radeon 8060S, with the
default settings. Greedy answers to the 500 test problems:

| | all tests pass | only the shown test | a code block | tokens per answer |
|---|---:|---:|---:|---:|
| before | 26.4% | 6.8% | 97.8% | 251 |
| after 50 steps | 33.4% | 8.2% | 99.8% | 77 |
| after 100 steps | 37.2% | 9.8% | 99.8% | 52 |
| after 150 steps | 36.2% | 8.8% | 100.0% | 55 |
| after 200 steps | 37.8% | 9.2% | 99.8% | 58 |

Sampled answers (16 per problem, 200 problems) and GSM8K (500 problems):

| | pass@1 | pass@4 | pass@16 | GSM8K, on an `Answer:` line | GSM8K, in any form |
|---|---:|---:|---:|---:|---:|
| before | 15.5% | 34.4% | 52.0% | 8.0% | 42.6% |
| after | 33.0% | 42.8% | 52.0% | 1.4% | 43.4% |

Unlike the maths run, the format was never the problem: 97.8% of the answers
had a code block before training. So the first column measures skill, and it
rose by 11 points, from 26.4% to 37.8%, most of that by step 100. With 500
problems each figure has a standard error of about 2 points, so the rise is real
and the wobble between 36.2% and 37.8% at the end is not. Meanwhile the reward
on the training problems rose from 0.21 to 0.67 and was still climbing. The
script drew about 5,400 problems over the run, so each of the 464 training
problems came round more than 11 times, and the later steps mostly fitted
problems the model had seen before.

The second table says what kind of improvement it was. pass@1 more than
doubled, from 15.5% to 33.0%, and pass@16 didn't move at all: 52.0% before and
after. The model didn't learn to solve problems it couldn't solve before, given
sixteen tries. It learned to give, on its first try, an answer it could already
reach in some of them. Yue et al. (2025) found the same pattern across models,
tasks and RL algorithms, with k up to the hundreds, and called the base model an
upper bound on what this kind of RL elicits. One run of a small model can't
settle the question, and much longer runs, with a KL penalty and a reference
model reset from time to time, have been reported to go beyond the starting
model (Liu et al., 2025). The point here is that pass@1 alone would never have
shown the difference.

The answers shrank from 251 tokens to 58. The reward says nothing about length,
but an explanation after the code earns nothing, and a long answer risks being
cut off at 400 tokens with its code block unfinished. What the model kept was
the code. That habit then crossed over to maths: on GSM8K, the share of right
answers stated on an `Answer:` line fell from 8.0% to 1.4%, while the share right
in any form held (42.6% and 43.4%). Training on code didn't hurt the arithmetic,
but the model stopped writing the line the maths verifier reads. Had I scored
GSM8K with `stated` only, I would have reported that RL on Python destroyed the
model's maths.

Copying the shown test stayed rare: answers that pass only that test went from
6.8% to between 8% and 10%. The two such answers the script printed after
training were wrong attempts at their tasks, not answers built around the test
(a function asked to find words joined by underscores that splits on the
underscore and always reports a match). With the hidden tests in the reward,
copying never paid.

Dynamic sampling got expensive as the model improved. At first it drew 19
problems per step to find 8 useful groups; from step 120 on it often drew all 32
it was allowed and still found only 5 to 7. More and more groups came out all
right, and a problem the model always solves teaches it nothing. That is the
table of *Build it* again, from the other side: at p = 0.9, 43 groups in 100 are
wasted.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-27).

- **P1.** A group of four answers earns the rewards 3, 1, 0 and 0. Compute the four
  advantages (r − mean) / std.
- **P2.** The pretrained model picks A or B with probability ½ each. A earns 1 and
  B earns 0, and β = 1 / ln 3. What does the formula p ∝ p_ref · e^(r/β) give?
  Compare reward − β · KL for that answer, for always choosing A, and for the
  pretrained model.
- **P3.** Two tokens with probability ½ each earn 11 and 10. Compute r · (onehot − p)
  for either draw. Then subtract the mean reward first. What happened to the
  average, and what to the noise?
- **P4.** A row of the gate answers 1 with probability p, and earns r₁ for a 1 and r₀
  for a 0. Show that with the baseline b = (1 − p)·r₁ + p·r₀, both answers push the
  row's logit by the same amount, p(1 − p)(r₁ − r₀). Towards which answer's reward
  does b lean when p is close to 1?
- **P5.** A reward model gives two answers the rewards 2.0 and 0.5. Under
  Bradley–Terry, how likely is a person to prefer the first? And if both rewards
  were 10 higher?
- **P6.** A group teaches something only if it has both right and wrong answers.
  How likely is that when the model is right half the time and G = 4? When it is
  right 10% of the time and G = 8?
- **P7.** Six of eight attempts are right. What are the advantages of the right and
  the wrong ones? Which attempts push hardest on the model?
- **P8.** A model solves a problem in 4 of 16 sampled attempts. What are its pass@1
  and pass@4 on that problem?
- **I1.** Check P2 without the formula: try p = 0.001, 0.002, … 0.999 and keep the
  best.
- **I2.** The model is right 5% of the time. How large must a group be for at least
  half of the groups to teach something?
- **I3.** Check P8 with `math.comb`. Then take a model that solves half of the
  problems in 2 of 16 attempts and the other half in none, and train it until it
  solves the first half in 12 of 16. What happens to pass@1, and to pass@16?

## Exercises

1. Derive the formula: maximize Σ p_i r_i − β Σ p_i log(p_i / p_ref,i) subject
   to Σ p_i = 1.
2. In `gate.py`, train the OR neuron's own two weights and bias with RL, instead
   of a logit per row. Does it reach AND? Does it land on the formula for β > 0?
   (Which tables of logits can a single neuron express?)
3. In `gate.py`, use a baseline of 0 instead of the group's mean. What changes at
   β = 0, and how fast? Then add 10 to every reward and compare both again.
4. Run `grpo.py` for 200 steps at β = 0.2 (`--steps 200`). Does the collapse
   come back? GRPO divides its advantages by their standard deviation. Why does
   the formula no longer tell you where it ends?
5. Make the tiny model's reward sparse (`--target kernel`: a 3% base rate). Why
   does learning stall, and what would fix it (bigger groups? reward shaping?)
6. DPO on the gate: for each row, make pairs of the right answer over the wrong
   one, and train the four logits with −log σ(β·(Δ log p − Δ log p_ref)), where
   Δ is the chosen answer minus the rejected one. Where does it end, whatever β
   is? What do unanimous preferences say about r(A) − r(B), under Bradley–Terry?
7. In `preferences.py`, take the length out of the features. Then also keep only
   the pairs whose answers differ in length by less than 20%. How much of the
   reward model's 61% is left?
8. In `rlvr.py`, give 0.2 for an `Answer:` line with a wrong number and 1 for a
   right one. What do you expect in the first 50 steps, and what could the model
   learn to do instead of maths?
9. Drop the negative weights in `rlvr.py` and train only on the right attempts.
   This is close to rejection sampling plus fine-tuning, which chapter 28 builds.
   What is lost?
10. Give `rlvr_code.py` partial credit: the share of the three tests that pass.
    Predict what happens to "only the shown test" before you run it.
11. Run `rlvr_code.py` with `--epochs 1` and `--epochs 4`. Count the tokens whose
    ratio hits the clip in each step. Does reusing batches buy anything per hour?
12. Write a reward for something you can check in ten lines: valid JSON, a sorted
    list, a haiku's line count. First write down how you would cheat. Then read
    `judge.py` and find a way an answer could still report success, and close it.

## Further reading

- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* 8, 1992. REINFORCE, the policy gradient. <https://doi.org/10.1007/BF00992696>
- Schulman et al., "Proximal policy optimization algorithms", 2017. PPO. <https://arxiv.org/abs/1707.06347>
- Schulman et al., "High-dimensional continuous control using generalized advantage estimation", ICLR 2016. How to turn a value network into advantages. <https://arxiv.org/abs/1506.02438>
- Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning in open language models", 2024. Introduces GRPO. <https://arxiv.org/abs/2402.03300>
- Christiano et al., "Deep reinforcement learning from human preferences", NeurIPS 2017. <https://arxiv.org/abs/1706.03741>
- Ziegler et al., "Fine-tuning language models from human preferences", 2019. The KL penalty for language models. <https://arxiv.org/abs/1909.08593>
- Stiennon et al., "Learning to summarize from human feedback", NeurIPS 2020. <https://arxiv.org/abs/2009.01325>
- Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022. InstructGPT. <https://arxiv.org/abs/2203.02155>
- Bradley and Terry, "Rank analysis of incomplete block designs: I. The method of paired comparisons", *Biometrika* 39, 1952. <https://doi.org/10.2307/2334029>
- Bai et al., "Training a helpful and harmless assistant with reinforcement learning from human feedback", 2022. The HH-RLHF data. <https://arxiv.org/abs/2204.05862>
- Gao, Schulman and Hilton, "Scaling laws for reward model overoptimization", 2022. <https://arxiv.org/abs/2210.10760>
- Singhal et al., "A long way to go: investigating length correlations in RLHF", 2023. <https://arxiv.org/abs/2310.03716>
- Rafailov et al., "Direct preference optimization: your language model is secretly a reward model", NeurIPS 2023. <https://arxiv.org/abs/2305.18290>
- Tunstall et al., "Zephyr: direct distillation of LM alignment", 2023. <https://arxiv.org/abs/2310.16944>
- Lambert et al., "Tülu 3: pushing frontiers in open language model post-training", 2024. Names RLVR. <https://arxiv.org/abs/2411.15124>
- Cobbe et al., "Training verifiers to solve math word problems", 2021. The GSM8K data set. <https://arxiv.org/abs/2110.14168>
- DeepSeek-AI, "DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning", 2025. RLVR at scale. <https://arxiv.org/abs/2501.12948>
- Liu et al., "Understanding R1-Zero-like training: a critical perspective", 2025. What the template and the normalization do. <https://arxiv.org/abs/2503.20783>
- Austin et al., "Program synthesis with large language models", 2021. The MBPP data set. <https://arxiv.org/abs/2108.07732>
- Chen et al., "Evaluating large language models trained on code", 2021. HumanEval, and how to estimate pass@k. <https://arxiv.org/abs/2107.03374>
- Le et al., "CodeRL: mastering code generation through pretrained models and deep reinforcement learning", NeurIPS 2022. RL from unit tests, before GRPO. <https://arxiv.org/abs/2207.01780>
- Yu et al., "DAPO: an open-source LLM reinforcement learning system at scale", 2025. Dynamic sampling and the higher clip. <https://arxiv.org/abs/2503.14476>
- Baker et al., "Monitoring reasoning models for misbehavior and the risks of promoting obfuscation", 2025. Reward hacking in coding environments. <https://arxiv.org/abs/2503.11926>
- Yue et al., "Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?", 2025. pass@k at large k. <https://arxiv.org/abs/2504.13837>
- Liu et al., "ProRL: prolonged reinforcement learning expands reasoning boundaries in large language models", 2025. The other side of that question. <https://arxiv.org/abs/2505.24864>
- Amodei et al., "Concrete problems in AI safety", 2016, and Skalse et al., "Defining and characterizing reward hacking", NeurIPS 2022. <https://arxiv.org/abs/1606.06565>, <https://arxiv.org/abs/2209.13085>
- Qwen team, "Qwen2.5 technical report", 2024. The model of the real runs. <https://arxiv.org/abs/2412.15115>
