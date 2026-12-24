# 28. Rewards a program can check

**Read:** `python/llm/rlvr.py`; the first half of `python/llm/scoring.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group test pytest tests/test_scoring.py   # the reward, on small examples
    uv run --group llm llm/rlvr.py                     # train and score (over an hour)

Chapter 27 trained the model on good answers that someone else had written.
Here it sees none. It attempts each problem several times, a program checks the
results, and the attempts that worked become more likely. This is
**reinforcement learning with verifiable rewards** (RLVR), a name from the
Tülu 3 paper (Lambert et al., 2024).

The algorithm is chapter 25's GRPO without its KL penalty (see *The KL penalty
and clipping*). Chapter 25 used it to teach a tiny model to write "the"; here
it teaches grade-school maths to Qwen2.5-0.5B-Instruct, an ordinary small chat
model.

## Verifiers

RLHF asks a second neural network how good an answer is. That network can be
wrong, and the model in training will find out where. A **verifier** is a
program with a definite answer: the number matches the key, the unit tests pass,
the proof compiles.

That narrows what you can train on (no program can tell you whether a poem is
good), but where a verifier exists it is cheap and tireless, and it needs only
the *result*. My data set, GSM8K (Cobbe et al., 2021), has 7,473 training
problems, each with a worked solution that ends like this: `#### 72`. I keep the
72 and throw the solution away:

```python
return [(r["question"], to_number(r["answer"].split("####")[1])) for r in ...]
```

How to get to 72 is the model's business. Only the form of the result is fixed:
after each question, the prompt says "Reason step by step, briefly. Then end
with one last line of the form `Answer: <number>`" (`ASK` in `rlvr.py`).

## Build it: two verifiers

"Check the number" sounds like one line of code, and it nearly is; the trouble
is deciding *which* number. Here are two versions, tried on six attempts at a
problem whose correct answer is 12. Save as `python/mine/checker.py`:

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

The first table shows what each verifier accepts. `anywhere` reads the whole
text; `stated` reads only the line after the last `Answer:`, and gives 0 when
there is no such line. Both take the *last* number they read and compare it
with the key as a number, so `$12.00` counts as 12. Taking the last number is
also why the fourth attempt fails both (its last number is 3), and why the
sixth does too (13).

Now look at the fifth attempt. Its arithmetic is false (5 + 7 isn't 13), and
both verifiers give it full marks anyway. A verifier checks the result and never
reads the reasoning, so wrong reasoning that lands on right answers often
enough is rewarded like any other.

The third attempt has the opposite problem: it is right, and `stated` rejects it
because it didn't use the form I asked for. A strict form makes the verifier
reliable. It also means the model earns reward for two different skills,
solving and *formatting*, and the reward can't tell you which of them improved.
That is why the results at the end of the chapter score every answer with both
verifiers.

The second table is about learning. GRPO compares attempts within a group, so a
group in which every attempt is right (or every one wrong) teaches nothing. If
each attempt succeeds with probability p, a group of G has something to teach
with probability

    1 − p^G − (1 − p)^G

With eight attempts at a problem the model gets right 1% of the time, 92 groups
in 100 are wasted; at 90%, 43 in 100. **RL needs problems that are neither too
hard nor too easy for this model.** That requirement is behind two of my
choices: I don't start from a base model, and I don't use olympiad problems.
The table also shows why bigger groups help when successes are rare: at 1%, the
share of groups with something to teach goes from 0.08 with G = 8 to 0.28 with
G = 32.

## The training step

Four lines of `main` do the work, in the order sample, check, compare, update:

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
harder it is pushed.

A group that is all right or all wrong has a standard deviation of 0.
Chapter 25 added a small ε to avoid dividing by zero; `advantages` instead gives
every attempt in such a group an advantage of 0. These are the wasted groups of
*Build it*: their attempts carry no weight, and `update` skips them. If no group
in a step has anything to teach, the step changes nothing at all.

**Update.** Every token of an attempt gets the attempt's advantage as its
weight, and the loss is the weighted cross-entropy of chapter 25:

```python
logits = (h @ head.T).float()
return (weight * cross_entropy(logits, target, reduction="none")).sum()
```

The prompt is masked out as in chapter 27: only the tokens the model wrote are
counted, and the sum is divided by their number (over the attempts that carry
weight). Then the gradient is clipped to a norm of 1 and AdamW takes one step,
with no weight decay, because the model should move only where a reward says so.

Chapter 27's plain fine-tuning used this same function. There, the target was a
token someone else wrote, with a weight of 1; here it is a token the *model*
wrote, with a weight that says how well its attempt went. Seen from the loss, RL
is fine-tuning on the model's own attempts, with negative weights for the bad
ones.

The whole attempt gets one weight, good steps on the way to a wrong answer
included, and the model is never told where it went wrong: this is chapter 25's
credit assignment problem. A chess player taught this way would hear the result
of every game and never which move lost it. Averaged over many attempts, the
steps that tend to lead to right answers come out ahead, but the signal is
noisy, which is why RL needs so many samples.

### The KL penalty and clipping

In chapter 25, each token's weight had a second term:

    w_t = A_i − β (log p(token_t) − log p_ref(token_t))

p_ref is the model as it was before training. The β term charges every token
for how far the model has drifted from that starting point, so a model that
abandons its old behaviour to game the reward pays for it. Chapter 25's run
needed this penalty: without it, the model fell into "thethethe". My script has
no β term, which is the same as β = 0. The weight is the advantage alone, and no
frozen copy of the starting model is kept to compute p_ref.

This run gets away without the penalty because the verifier is much harder to
fool than a count of "the", the learning rate is small (2·10⁻⁶, fifteen times
below chapter 27's), and the run is short. None of these is a guarantee, so the
script also measures two things the reward doesn't: whether the final number is
right in *any* form, and how long the answers are. If you train longer, keep
watching both.

PPO's ratio clipping (chapter 25) is left out too, and here that costs nothing.
Each batch of attempts is used for one optimizer step and then thrown away, so
the ratio is exactly 1.

## Results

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

The last column is answer length, the second thing the script measures because
it has no KL penalty. The answers got shorter: from 268 tokens to 123 in the
first 50 steps, then between 161 and 169.

Meanwhile the reward on the training problems (the sampled attempts, averaged
over 10 steps) kept rising, from 0.50 around step 100 to 0.63 around step 200,
and the test score didn't follow. That gap is the reason to score problems the
model never trained on. Most of the gain is formatting, about 6 points may be
maths, and one run can't settle it.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-28).

- **P1.** A group teaches something only if it has both right and wrong answers.
  How likely is that when the model is right half the time and G = 4? When it is
  right 10% of the time and G = 8?
- **P2.** Six of eight attempts are right. What are the advantages of the right and
  the wrong ones? Which attempts push hardest on the model?
- **I1.** The model is right 5% of the time. How large must a group be for at least
  half of the groups to teach something?

## Exercises

1. Give 0.2 for an `Answer:` line with a wrong number and
   1 for a right one. What do you expect in the first 50 steps, and what could
   the model learn to do instead of maths?
2. Compare 8 problems × 8 attempts with 16 × 4 and 2 × 32 at the
   same cost. Use the formula above to predict which has the most useful groups,
   given the reward at the start.
3. GSM8K comes with the worked solutions this
   chapter threw away. Fine-tune on them with chapter 27's loss and score the
   result the same way. Then think about which data you'd need for each method
   on a task of your own.
4. Drop the negative weights and train only on the right
   attempts. This is close to rejection sampling plus fine-tuning. What is lost?
5. Write a reward for something you can check in ten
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
