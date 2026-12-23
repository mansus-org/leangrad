# 27. Rewards a program can check

**Read:** `python/llm/rlvr.py`; the first half of `python/llm/scoring.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group test pytest tests/test_scoring.py   # the reward, on small examples
    uv run --group llm llm/rlvr.py                     # train and score (over an hour)

Chapter 26 showed the model good answers. This chapter shows it none. The model
attempts a problem several times, a program checks the results, and the attempts
that worked become more likely. This is **reinforcement learning with verifiable
rewards** (RLVR), a name from the Tülu 3 paper (Lambert et al., 2024).

The algorithm is chapter 25's GRPO, unchanged. There, a tiny model learned to
write "the". Here, Qwen2.5-0.5B-Instruct, an ordinary small chat model,
practises grade-school maths.

## What makes a reward verifiable

RLHF asks a second neural network how good an answer is. That network can be
wrong, and the model in training will find out where. A **verifier** is a
program with a definite answer: the number matches the key, the unit tests pass,
the proof compiles.

That narrows what you can train on. No program can check whether a poem is good. But
where one exists, it is cheap, it never tires, and it needs only the *result*.
Our data set, GSM8K (Cobbe et al., 2021), has 7,473 training problems, each with
a worked solution that ends like this: `#### 72`. We keep the 72 and throw the
solution away:

```python
return [(r["question"], to_number(r["answer"].split("####")[1])) for r in ...]
```

How to get to 72 is the model's business.

## Build it: a checker, and what it misses

"Check the number" sounds like one line. Try two versions on six answers whose
truth is 12. Save as `python/mine/checker.py`:

```python
import re
import numpy as np

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

def last_number(text):
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None

def anywhere(text, truth):                       # the last number, wherever it is
    return float(last_number(text) == truth)

def stated(text, truth):                         # the number on the last "Answer:" line
    _, marker, rest = text.rpartition("Answer:")
    return float(bool(marker) and last_number(rest.strip().split("\n")[0]) == truth)

attempts = ["5 + 7 = 12.\nAnswer: 12", "Answer: $12.00", "The answer is 12.",
            "It is 12. I checked it 3 times.", "5 + 7 = 13, so 13 - 1.\nAnswer: 12", "Answer: 12 or 13"]
print("anywhere  stated")
for a in attempts:
    print(f"{anywhere(a, 12):8.0f} {stated(a, 12):7.0f}  {a!r}")

# How often can a group of G attempts teach anything? Not if all are right or all wrong.
rng = np.random.default_rng(0)
print("\np(right)  G=2   G=8   G=8, simulated   G=32")
for p in (0.01, 0.1, 0.3, 0.5, 0.9):
    f = lambda G: 1 - p**G - (1 - p)**G
    right = rng.random((100000, 8)) < p
    mixed = right.any(axis=1) & ~right.all(axis=1)
    print(f"{p:8.2f}  {f(2):.2f}  {f(8):.2f}  {mixed.mean():.2f}             {f(32):.2f}")
```

```
$ uv run mine/checker.py
anywhere  stated
       1       1  '5 + 7 = 12.\nAnswer: 12'
       1       1  'Answer: $12.00'
       1       0  'The answer is 12.'
       0       0  'It is 12. I checked it 3 times.'
       1       1  '5 + 7 = 13, so 13 - 1.\nAnswer: 12'
       0       0  'Answer: 12 or 13'

p(right)  G=2   G=8   G=8, simulated   G=32
    0.01  0.02  0.08  0.08             0.28
    0.10  0.18  0.57  0.57             0.97
    0.30  0.42  0.94  0.94             1.00
    0.50  0.50  0.99  0.99             1.00
    0.90  0.18  0.57  0.57             0.97
```

Look at the fifth attempt. Its arithmetic is false (5 + 7 isn't 13) and both checkers
give it full marks. A verifier checks the result, not the reasoning. If wrong
reasoning reaches right answers often enough, it is rewarded.

The third attempt is the opposite: right, but `stated` rejects it, because it
didn't use the form we asked for. A strict form makes the checker reliable, and
it has a price. The model now earns reward for two different skills, solving
and *formatting*, and the reward can't tell you which one improved. Remember this
when we get to the results.

The second table is about learning. GRPO compares attempts within a group, so a
group that is all right or all wrong teaches nothing. If each attempt succeeds
with probability p, a group of G has something to teach with probability

    1 − p^G − (1 − p)^G

With eight attempts at a problem the model gets right 1% of the time, 92 groups
in 100 are wasted. At 90% it is 43 in 100. **RL needs problems that are neither
too hard nor too easy for this model.** That is why we don't start from a base
model or from olympiad problems, and why bigger groups help when successes are rare.

## The training step

Four lines of `main` do the work, in the order sample, check, compare, update:

```python
answers = attempts(model, tok, prompts, opts.max_new, sample=True)
r = np.array([reward(...) for ...]).reshape(opts.problems, opts.group)
weights = advantages(r)
update(model, prompts, answers, weights.reshape(-1))
```

**Sample.** Eight problems, eight attempts each, at temperature 1, from the
model as it is now. Temperature matters: greedy decoding would give eight equal
attempts, and nothing to compare. Prompts of different lengths are padded on the
*left*, so that all of them end at the column where writing starts.

**Check.** `reward` is `stated` from above: 1 or 0.

**Compare.** `advantages` subtracts the group's mean and divides by its standard
deviation. For a group with 2 right attempts out of 8, the mean is 0.25 and the
standard deviation 0.433:

| attempt | reward | advantage |
|---|---:|---:|
| each of the 2 right ones | 1 | +1.73 |
| each of the 6 wrong ones | 0 | −0.58 |

The advantages of a group add up to zero. The rarer a success is, the harder it
is pushed.

**Update.** Every token of an attempt gets the attempt's advantage as its
weight, and the loss is the weighted cross-entropy of chapter 25:

```python
logits = (h @ head.T).float()
return (weight * cross_entropy(logits, target, reduction="none")).sum()
```

Put this beside chapter 26's plain fine-tuning. The loss is the same function.
There, the target was a token someone else wrote, with weight 1. Here, it is a token the
*model* wrote, with a weight that says how well things went. RL is fine-tuning on your
own attempts, with negative weights for the bad ones.

The whole attempt gets one weight, including its good steps on the way to a
wrong answer. The model isn't told where it went wrong. Averaged over many
attempts, steps that tend to lead to right answers come out ahead. It is a noisy
signal, which is why RL needs so many samples.

### What we left out

Chapter 25's run needed a KL penalty, or the model fell into "thethethe". This
script has none. The checker is much harder to fool than a count of "the", the
learning rate is small (2·10⁻⁶, fifteen times below chapter 26's), and the run is short.
Those are reasons, not guarantees. So the script also measures things the reward
doesn't: whether the final number is right in *any* form, and how long the
answers are. If you train longer, keep watching both.

## Results

One run of 200 steps. Each row scores the same 500 test problems.

| | right, on an `Answer:` line | right in any form | tokens per answer |
|---|---:|---:|---:|
| before | 7.8% | 42.8% | 268 |
| after 50 steps | 43.2% | 43.4% | 123 |
| after 100 steps | 50.0% | 50.2% | 167 |
| after 150 steps | 51.2% | 51.4% | 161 |
| after 200 steps | 49.0% | 49.0% | 169 |

Read the first two columns together. The reward sees only the first, and in 50
steps it rises more than fivefold. The second barely moves: the model could
already do those problems and has learned to state the answer where the checker
looks. That is formatting, not maths. By step 100 the second column has risen
too, by 7 points, and then it stops: the last three rows differ by less than
chance would explain. With 500 problems each figure has a standard error of
about 2 points.

Meanwhile the reward on the training problems kept rising, from 0.50 around step
100 to 0.63 around step 200. The test score didn't follow. That gap is why you
score problems the model never trained on. So the honest summary is: most of the
gain is formatting, about 6 points may be maths, and one run can't settle it.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-27).

- **P1.** A group teaches something only if it has both right and wrong answers.
  How likely is that when the model is right half the time and G = 4? When it is
  right 10% of the time and G = 8?
- **P2.** Six of eight attempts are right. What are the advantages of the right and
  the wrong ones? Which attempts push hardest on the model?
- **I1.** The model is right 5% of the time. How large must a group be for at least
  half of the groups to teach something?

## Exercises

1. **A better verifier?** Give 0.2 for an `Answer:` line with a wrong number and
   1 for a right one. What do you expect in the first 50 steps, and what could
   the model learn to do instead of maths?
2. **Group size.** Compare 8 problems × 8 attempts with 16 × 4 and 2 × 32 at the
   same cost. Use the formula above to predict which has the most useful groups,
   given the reward at the start.
3. **Same data, plain fine-tuning.** GSM8K has worked solutions. Fine-tune on
   them with chapter 26's loss and score the result the same way. Then
   think about which data you'd need for each method on a task of your own.
4. **Keep the best.** Drop the negative weights and train only on the right
   attempts. This is close to rejection sampling plus fine-tuning. What is lost?
5. **Another verifier.** Write a reward for something you can check in ten
   lines: valid JSON, a sorted list, a haiku's line count. First write down how
   you would cheat, as in chapter 25.

## Further reading

- Lambert et al., "Tülu 3: pushing frontiers in open language model post-training", 2024. Names RLVR. <https://arxiv.org/abs/2411.15124>
- Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning in open language models", 2024. GRPO. <https://arxiv.org/abs/2402.03300>
- DeepSeek-AI, "DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning", 2025. The same recipe at scale. <https://arxiv.org/abs/2501.12948>
- Cobbe et al., "Training verifiers to solve math word problems", 2021. The GSM8K data set. <https://arxiv.org/abs/2110.14168>
- Qwen team, "Qwen2.5 technical report", 2024. The model we train. <https://arxiv.org/abs/2412.15115>
- Liu et al., "Understanding R1-Zero-like training: a critical perspective", 2025. What the template and the normalization do. <https://arxiv.org/abs/2503.20783>
- Yue et al., "Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?", 2025. <https://arxiv.org/abs/2504.13837>
