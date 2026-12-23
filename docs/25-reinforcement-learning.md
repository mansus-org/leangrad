# 25. Reinforcement learning

**Read:** `python/examples/grpo.py`; the `weighted` option of `build` in
`python/src/leangrad/transformer.py`.
**Run:** `cd python && uv run examples/grpo.py [--steps 60] [--target the] [--beta 0.2]`

## The idea

Pretraining teaches a model to imitate. Reinforcement learning (RL) teaches it
to *achieve*. No one shows it the right answer. The model generates, a
**reward** scores the result, and training makes high-reward generations more
likely. Where the reward comes from:

- **RLHF** (reinforcement learning from human feedback): a model of human
  preferences;
- **RLVR** (verifiable rewards): a checker, such as a math answer key or unit
  tests. This is how today's "reasoning" models are trained, and chapter 28
  does it with a real one.
- **DPO** skips RL by training directly on preference pairs.

## The policy gradient

Chapter 17 did the mathematics. To raise the average reward, draw samples and
add up

    (r − baseline) · ∇ log p(sample)

A sample that did better than the baseline becomes more likely, and one that
did worse less likely. This is the **policy gradient**, also called REINFORCE.
The baseline doesn't change the average, only the noise. **GRPO** samples a
group of answers to the same prompt and uses the group's average as the
baseline.

## Build it: RL on four tokens

Shrink the language model to a single choice between four tokens. Then we can
see everything. Save as `python/mine/bandit.py`:

```python
import numpy as np

reward = np.array([0.0, 0.2, 1.0, 0.5])          # what each of 4 "tokens" is worth
ref = np.array([0.6, 0.3, 0.01, 0.09])           # the pretrained model: the best one is rare

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def train(beta, steps=20000, group=16, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    z = np.log(ref)                              # start at the pretrained model
    for _ in range(steps):
        p = softmax(z)
        a = rng.choice(4, size=group, p=p)       # generate
        score = reward[a] - beta * np.log(p[a] / ref[a])
        advantage = score - score.mean()         # better or worse than the group?
        g = np.zeros(4)
        for token, adv in zip(a, advantage):
            g += adv * (np.eye(4)[token] - p) / group   # advantage times d log p(token) / dz
        z = z + lr * g                           # uphill: more reward
    return softmax(z)

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print("pretrained       ", ref, f" reward {ref @ reward:.2f}")
    for beta in (0.0, 0.1, 0.3, 1.0):
        p = train(beta)
        line = f"beta {beta}  learned {p}  reward {p @ reward:.2f}"
        if beta > 0:
            line += f"  formula {softmax(np.log(ref) + reward / beta)}"
        print(line)
```

```
$ uv run mine/bandit.py
pretrained        [0.6  0.3  0.01 0.09]  reward 0.11
beta 0.0  learned [0.   0.   0.99 0.  ]  reward 1.00
beta 0.1  learned [0.   0.01 0.93 0.05]  reward 0.96  formula [0.   0.01 0.93 0.06]
beta 0.3  learned [0.31 0.3  0.14 0.25]  reward 0.33  formula [0.31 0.3  0.14 0.25]
beta 1.0  learned [0.53 0.32 0.02 0.13]  reward 0.15  formula [0.53 0.32 0.02 0.13]
```

With β = 0 the model finds the best token, though the pretrained model gave it
only 1%, and forgets all the others. If the reward is what you really want,
that's perfect. It rarely is: a reward is a stand-in, and optimizing it will
exploit any flaw in it. This is **reward hacking**.

The usual defence is a **KL penalty**: subtract β · KL(model ‖ pretrained) from
the reward. In code, each sample pays β · log(p / p_ref), what it costs to be
more likely now than before. This problem can be solved exactly (exercise 1).
The best distribution is

    p_i  ∝  p_ref,i · e^(r_i / β)

the pretrained model, tilted toward reward. Our samples find the formula's
answer to within 0.01. And you can read β from it: a reward advantage of β
multiplies the odds by e. A small β listens to the reward, a large one to the
pretrained model.

## GRPO, step by step

Now the real thing. Our reward is checkable in one line: how many times does
the model's 48-character continuation of a prompt contain the target text
("the" by default)?

For P prompts, sample G continuations each with the current model (chapter
22's decoder, at temperature 1). Score them. Then, within each prompt's group:

    advantage A_i = (r_i − mean(r)) / (std(r) + ε)

A continuation better than its siblings gets a positive advantage and a worse
one a negative advantage. A group whose rewards are all equal teaches nothing
and is skipped. Using the group as the baseline is what makes GRPO simple: no
separate value network, as PPO needs.

The update raises log p of every token of a positive continuation and lowers
it for negative ones:

    minimize  Σ_t w_t · cross_entropy_t,   w_t = A_i − β (log p(token_t) − log p_ref(token_t))

**Policy gradient.** Cross-entropy is −log p, so minimizing w·CE is
maximizing w·log p. That's the policy gradient: our existing tape computes it
with a per-token weight input (`build(..., weighted=True)`). No new op is
needed.

**KL penalty.** The β term charges every token for drifting from the
pretrained model p_ref. Without it, the model learns whatever games the reward
(write "the the the …") and stops writing anything else: **reward hacking**.
Treating the KL as part of each token's weight is how RLHF implementations
include it.

The samples come from the current model, with one optimizer step per batch.
That makes this plain on-policy policy gradient with a group baseline. PPO's
ratio clipping matters only when the same batch is reused for several steps.

<!-- figure: grpo | One GRPO step. Each sample's advantage says how much better than its group it scored; the update raises the log-probability of above-average samples and lowers the rest. -->

## Results

`uv run examples/grpo.py --beta β`: 60 steps of 4 prompts × 8 samples, about
35 seconds each. The reward counts "the" in a 48-character continuation; the
pretrained tiny model scores 0.38 on average.

| β | reward after 60 steps | the continuation of `ound thread t < 128⏎//` |
|---:|---:|---|
| 0 | 11.83 | `the the the the the the the the the the the the` |
| 0.05 | 15.67 | `thethethethethethethethethethethethethethethethe` |
| 0.2 (default) | 3.70 | `let al the d thef the s, Nathe dof Es pas. *Le` |
| 0.5 | 1.77 | `A 1  let Phe subly the and the of the stabor` |
| 1 | 1.22 | `lad + Aradel rt op read in, name , Vadis -re` |

(⏎ is a line break.) At β = 0 the model finds the reward's flaw within 20
steps: it writes "the " twelve times and nothing else. That is reward hacking.
At β = 0.05 the penalty exists but is too weak: a sample's advantage is about
±1, while each collapsed token's drift costs only 0.05 × a few nats. That run
went one better. Around step 50 it discovered that the reward never asked for
spaces, and "thethethe" fits sixteen into 48 characters, the highest score
there is. We hadn't thought of that when we wrote the reward. (This is one run
per β, so don't conclude that 0.05 is what made it happen.) At 0.2 the reward
still rises tenfold and the text stays this model's usual half-words, with
"the" wherever it fits. Higher β keeps the model closer to where it started and
gains less reward. That dial is the central trade-off of RLHF.

## Change the reward

The reward is one line, `reward` in `python/examples/grpo.py`:

```python
def reward(continuation: str) -> float:
    return float(continuation.count(opts.target))
```

Replace it with one of your own: the number of line breaks, minus the number of
repeated words, or 1 if all brackets are balanced. Before you run it, write
down how *you* would cheat. The model will usually find that and sometimes
something better. Designing rewards is mostly this exercise.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-25).

- **P1.** A group of four answers earns the rewards 3, 1, 0 and 0. Compute the four
  advantages (r − mean) / std.
- **P2.** The pretrained model picks A or B with probability ½ each. A earns 1 and
  B earns 0, and β = 1 / ln 3. What does the formula p ∝ p_ref · e^(r/β) give?
  Compare reward − β · KL for that answer, for always choosing A, and for the
  pretrained model.
- **I1.** Check P2 without the formula: try p = 0.001, 0.002, … 0.999 and keep the
  best.

## Exercises

1. Derive the formula: maximize Σ p_i r_i − β Σ p_i log(p_i / p_ref,i) subject
   to Σ p_i = 1.
2. In `bandit.py`, use a baseline of 0 instead of the group's mean. What
   changes at β = 0, and how fast? Then add 10 to every reward and compare both
   again.
3. Run 200 steps at β = 0.2 (`--steps 200`). Does the collapse come back? GRPO
   divides its advantages by their standard deviation. Why does the formula
   above no longer tell you where it ends?
4. Make the reward sparse (`--target kernel`: 3% base rate). Why does learning
   stall, and what would fix it (bigger groups? reward shaping?)
5. Add PPO's clipping: keep the sampling-time log-probs, take 4 steps per
   batch, and clip the ratio p/p_old to [0.8, 1.2].
6. DPO: from pairs of (better, worse) continuations, train directly with
   −log σ(β·(Δ log p − Δ log p_ref)), where Δ is better minus worse.
   Implement it with the weighted tape twice.

## Further reading

- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* 8, 1992. REINFORCE, the policy gradient. <https://doi.org/10.1007/BF00992696>
- Schulman et al., "Proximal policy optimization algorithms", 2017. PPO. <https://arxiv.org/abs/1707.06347>
- Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning in open language models", 2024. Introduces GRPO. <https://arxiv.org/abs/2402.03300>
- Christiano et al., "Deep reinforcement learning from human preferences", NeurIPS 2017. <https://arxiv.org/abs/1706.03741>
- Ziegler et al., "Fine-tuning language models from human preferences", 2019. The KL penalty for language models. <https://arxiv.org/abs/1909.08593>
- Stiennon et al., "Learning to summarize from human feedback", NeurIPS 2020. <https://arxiv.org/abs/2009.01325>
- Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS 2022. RLHF for assistants. <https://arxiv.org/abs/2203.02155>
- Lambert et al., "Tülu 3: pushing frontiers in open language model post-training", 2024. Names RL with verifiable rewards. <https://arxiv.org/abs/2411.15124>
- DeepSeek-AI, "DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning", 2025. <https://arxiv.org/abs/2501.12948>
- Rafailov et al., "Direct preference optimization: your language model is secretly a reward model", NeurIPS 2023. <https://arxiv.org/abs/2305.18290>
- Amodei et al., "Concrete problems in AI safety", 2016, and Skalse et al., "Defining and characterizing reward hacking", NeurIPS 2022. <https://arxiv.org/abs/1606.06565>, <https://arxiv.org/abs/2209.13085>
