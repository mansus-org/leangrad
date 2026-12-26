# 29. A System One model

**Read:** `python/llm/system_one.py`; the second half of
`python/llm/scoring.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/system_one.py       # train and score (~25 min)

Much of what people ask of language models is a small decision. Is this message
spam? Which team should get this ticket? How urgent is it? A chat model
*writes* its answer, one token at a time, and your program has to parse whatever
comes back and hope the "yes" it needs isn't buried in a paragraph of polite
hedging. This chapter turns a chat model into one that reads and decides, and
writes nothing at all.

## The idea

The name is TypeSafe AI's, whose model Jev is sold as a "System One model",
after the fast, intuitive half of the mind in Daniel Kahneman's *Thinking, Fast
and Slow*. Their documentation says what it does: it evaluates a state and
returns typed answers and probabilities. You give it some text and a closed
question, and you get one of three things back:

| kind | question | answer |
|---|---|---|
| yes/no (they call it Noul) | does the passage say so? | the probability of yes |
| choice | which of these options? | a probability for each option |
| score | where on this scale, of 2 to 10 levels? | the average level, weighted by probability |

**What we don't know.** TypeSafe hasn't published Jev's architecture, size, data
or loss. They call the training "reinforcement learning for calibrated
decisions" and describe it in words only. So this chapter isn't a copy of Jev.
It is the simplest way we know to get the same *interface* from an open model.
We aren't the first to try it: `systemone-lite` (see *Further reading*) also
starts from Qwen2.5-0.5B-Instruct and scores option tokens.

## An ordinary model almost does this already

A language model's output is a probability for every token (chapter 18), and
writing means picking one and running the model again. List the options as
letters, and the first token the model would write already holds the decision:

```python
listed = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(d.options))
text = f"{d.state}\n\nQuestion: {d.question}\n{listed}\n\nReply with one letter."
```

Run the model once and look at the scores of A, B and C at the last position.
Ignore every other token, and take the softmax over those three:

<!-- figure: decide | One decision. The model runs once, and only the scores of the option letters are computed. (The numbers are made up.) -->

```python
h = model.model(input_ids=ids).last_hidden_state[torch.arange(len(prompts)), last]
z = h.float() @ model.lm_head.weight[letters[:most]].float().T
```

The output layer has 151,936 rows, one per token, and the second line multiplies
by the rows of our letters and skips the rest. Since no other token is in the
softmax, the answer is always valid: the model can't reply "It depends" or
produce broken JSON. It costs one pass however long the option names are,
because the names are part of the prompt and the answer is a single token. And
you get every probability, the winner's and the others', so your program can act
on 0.97 and ask a person about 0.55.

No layer is added or removed, and the three kinds of question share this code:
yes/no is a choice between two options, and a score is a choice between ordered
levels, followed by an average:

```python
def expected_level(p):
    return float(p @ np.arange(len(p)))
```

If the model says 0.5 for level 2 and 0.5 for level 3, the score is 2.5.

## Calibration

A model is **calibrated** if, of all the times it says 80%, it is right 80% of
the time. That is a separate property from accuracy: a model can pick the right
options and still boast, like a forecaster who announces a 99% chance of rain on
days when it rains seven times in ten.

To measure it, sort the answers into bins by how sure the model was. In each bin,
compare the average confidence with the share that was right. The average gap,
weighted by the size of the bins, is the **expected calibration error** (ECE;
Guo et al., 2017, made it popular for neural networks). 0 is perfect.

### Build it: a boaster, cured

Two made-up models answer the same questions here: one knows the true
probabilities, and the other is three times too sure of itself. Save as
`python/mine/decide.py`:

```python
import numpy as np

rng = np.random.default_rng(0)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def ece(p, y, bins=10):                          # the gap between "how sure" and "how often right"
    sure, right = p.max(axis=1), p.argmax(axis=1) == y
    which = np.minimum((sure * bins).astype(int), bins - 1)
    return sum(abs(sure[which == b].sum() - right[which == b].sum()) for b in range(bins)) / len(y)

def nll(p, y):
    return -np.log(p[np.arange(len(y)), y]).mean()

# 20,000 questions with 4 options. The honest model knows each option's true probability.
honest = rng.normal(size=(20000, 4)) * 1.5
y = np.array([rng.choice(4, p=p) for p in softmax(honest)])
boaster = 3 * honest                             # same ranking, three times the logits
tune, test = slice(0, 10000), slice(10000, None)

def show(name, z):
    p = softmax(z[test])
    print(f"{name:22} right {np.mean(p.argmax(1) == y[test]):.1%}  sure {p.max(1).mean():.1%}"
          f"  ECE {ece(p, y[test]):.3f}  NLL {nll(p, y[test]):.3f}")

show("honest", honest)
show("boaster", boaster)
grid = np.linspace(0.5, 6, 111)
T = min(grid, key=lambda t: nll(softmax(boaster[tune] / t), y[tune]))
show(f"boaster, T = {T:.2f}", boaster / T)
```

```
$ uv run mine/decide.py
honest                 right 60.8%  sure 61.3%  ECE 0.015  NLL 0.949
boaster                right 60.8%  sure 84.3%  ECE 0.235  NLL 1.460
boaster, T = 3.00      right 60.8%  sure 61.3%  ECE 0.015  NLL 0.949
```

The boaster is right exactly as often as the honest model, since tripling the
scores doesn't change which one is largest. It only talks bigger, saying 84% on
average and delivering 61%. The cross-entropy (NLL) notices, rising from 0.949
to 1.460, and ECE puts the gap at 0.235 against the honest model's 0.015.

The cure is to divide all scores by one number, a **temperature** T, chosen on
separate data to make the right answers likeliest. The last three lines of the
program search for it and find 3.00, the factor I put in. This is **temperature
scaling**. It can't make a model more accurate, and it can only fix being too
sure (or not sure enough) *everywhere by the same factor*. The unseen task in
the results runs into that limit.

Always read ECE next to accuracy: a model that ignores the question and always
reports the base rate is perfectly calibrated and no use to anyone. The number
of test questions matters too. With few of them even a perfect model shows some
ECE by chance; the honest model above has 0.015, with 10,000 questions.

## Training it

The loss is cross-entropy over the options:

```python
z = option_logits(model, letters, prompts, counts)
loss = torch.nn.functional.cross_entropy(z, labels)
```

This is chapter 26's plain fine-tuning, shrunk to an answer one token long and a
vocabulary of at most 14 letters. It is also a sensible loss for calibration:
chapter 17 showed that the cross-entropy is lowest when the model's
probabilities equal the true ones, so boasting costs something on every question
the model gets wrong.

For data, I rewrote four public sets as decisions:

| task | data set | question | options |
|---|---|---|---|
| yes/no | BoolQ | a question about a passage | yes, no |
| choice | DBpedia | what is this text about? | 3 to 14 topics |
| score | HelpSteer2 | how long-winded is this reply? | 5 levels |
| unseen | Banking77 | what does this customer need? | 8 of 77 |

I train on 4,000 decisions from each of the first three. The fourth is **never
trained on**; it is there to ask whether the model learned to decide, or only
learned three tasks.

In a choice, `pick` draws the wrong options at random and shuffles them all, so
the letter says nothing about the answer. That shuffle does a lot of work:
without it, the model could get away with learning "topic 7 is always G", which
is far easier than reading the options and useless on a new question.

Everything else is chapter 21's: AdamW at 10⁻⁵, 5% warmup, cosine decay, one
epoch of 750 steps of 16 decisions each. The warmup probably matters here. In a
short test (37 steps, one of them warmup), accuracy on "choice" collapsed from
71% to 11%; in the full run, with 37 warmup steps, it didn't. Adam's first steps
move every weight by about the full learning rate, however small its gradient,
with one noisy batch to choose the direction, and that is a lot of trust to
place in sixteen examples. I didn't test the two runs' other differences
separately.

## Results

Test decisions the model never saw (1,000 of each kind, 264 for the score):

| task | accuracy before | after | a guess that ignores the text | sure of it, after | ECE before | after |
|---|---:|---:|---:|---:|---:|---:|
| yes/no | 65.9% | **79.1%** | 61.3% | 80.2% | 0.093 | 0.027 |
| choice | 65.2% | **98.9%** | 15.0% | 99.4% | 0.186 | 0.006 |
| score | 18.9% | **65.9%** | 59.5% | 70.6% | 0.447 | 0.057 |
| unseen | 46.8% | **65.4%** | 12.5% | 64.1% | 0.214 | 0.100 |

Before you enjoy the accuracy after training, read the guess column. For yes/no
and the score, the guess always gives the commonest answer; for unseen, whose
eight options are shuffled, it is a blind pick, right one time in eight. "Sure
of it" is the probability the model gives its own answer, on average, and the
ECE columns compare that confidence with how often it is right.

Choice is solved, and DBpedia's topics are easy. Yes/no is a real gain: the
model started at 65.9%, barely above the 61.3% of "always yes", and finished at
79.1%.

The score's jump, from 18.9% to 65.9%, is the biggest in the table at 47
points, and it flatters the model. A program that answers "of medium length"
every time, without reading a word, gets 59.5%, so most of that gain is the
model learning how often each level turns up. The average level does better
than the likeliest level suggests: it is off by 0.42 levels, against 0.50 for
always saying "medium".

The unseen task matters most to me, because Banking questions were never in the
training data. Accuracy on it rose by 19 points, so the model learned more than
three tasks: reading the options and answering with a letter carries over. Don't
trust the size of that gain, though. With another random seed it was 8 points.
(Chapter 30 trains a small correction instead of all the weights and gets about
80% here, with both seeds.)

As for calibration, the model is now about as sure as it is right on the trained
tasks (80.2% sure and 79.1% right on yes/no), and no temperature was needed:
the best T, fitted on separate data, is 1.02. The yes/no ECE of
0.027 is what chance alone would give a perfect model with this many questions
(about 0.02), and so, nearly, is the score's (0.057 against 0.047 with 264
questions).

The unseen task is another matter. Its averages agree (64% sure, 65% right), yet
its ECE is 0.100, where chance would give 0.03. The bins show how both can be
true:

| how sure | questions | sure, on average | right |
|---|---:|---:|---:|
| 0.3 to 0.4 | 197 | 35% | 20% |
| 0.4 to 0.5 | 144 | 45% | 38% |
| 0.5 to 0.6 | 113 | 55% | 68% |
| 0.6 to 0.7 | 86 | 65% | 81% |
| 0.7 to 0.8 | 85 | 75% | 93% |
| 0.8 to 0.9 | 145 | 85% | 91% |
| over 0.9 | 203 | 96% | 98% |

(27 more questions fall below 0.3.) When the model is unsure, it is still too
sure: in the 0.3 to 0.4 bin it says 35% and is right 20% of the time. When it is
fairly sure, it is too modest, saying 75% and being right 93% of the time. In
the overall average the two errors cancel. One temperature can't cure that,
because it pushes all confidences the same way. **Calibration holds for the
kind of question the model was trained on.** Before you trust a probability on
your own task, measure it on your own labelled examples.

Being calibrated doesn't stop the model from being sure and wrong. Asked "Can
protein pass through the blood brain barrier?", where the right answer in the
data is no, it says yes, with 0.81. Calibration says that one in five such
answers is wrong, and this is one of them.

The one pass is also cheap: for one question of 120 tokens it takes 34 ms
(median of 20). Writing a 20-token JSON answer with the same model takes 391 ms,
11.5 times longer, and the confidence in that JSON is only more text the model
made up. This compares our two ways of using one small model through the same library,
not our model with anyone's product.

## Limits and next steps

A System One model has one pass to think. A problem that needs steps, such as
the maths problems of chapter 27, gives it nowhere to write them down; that is what "System Two"
would be for. A practical design uses both: decide fast, and pass the question
on when the probability is low. Exercise 6 has you plot that trade-off for this model.

Asking many questions about one long text can be made cheaper still. Our prompt
puts the state first, so its keys and values (chapter 22's cache) could be kept
and shared by all the questions. TypeSafe's documentation describes reading the
state once and evaluating questions in parallel. I haven't built it; that is
exercise 3.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-29).

- **P1.** A model answers ten questions. On five it says 90% and gets four right. On
  the other five it says 60% and gets two right. What is its ECE?
- **P2.** The levels 0, 1, 2 and 3 get the probabilities 0.1, 0.2, 0.4 and 0.3. What
  is the likeliest level, and what is the average level?
- **P3.** Two options have the logits 2 and 0. How sure is the model? How sure is it
  after dividing by a temperature of 2? Can this change the answer?
- **I1.** Compute P1 in the interpreter. Then change one number so that the ECE drops
  to 0.05 and the accuracy rises.

## Exercises

1. Load `work/system_one`, write a `Decision` for a
   question you care about, and label 50 examples by hand. Report accuracy, the
   commonest-answer baseline, and ECE.
2. Ask each unseen question twice, with the options
   reversed. How often does the answer change? Average the two sets of
   probabilities: does accuracy improve?
3. Run the state through the model with
   `use_cache=True`, then evaluate 10 questions as a batch on copies of the
   cache. Check that the probabilities match, then time it against 10 passes.
4. *Results* says that chance alone gives an ECE of about
   0.047 on the 264 score questions. Check it: take the model's confidences, invent
   right and wrong answers that match them exactly (right with the probability it
   claims), compute the ECE, and repeat 500 times. How does it change with 2,640
   questions?
5. Train on 12,000 decisions of one kind
   instead of 4,000 of three. What happens to the unseen task?
6. Answer only when the top probability is above t.
   Plot accuracy against the share of questions answered, for t from 0.3 to
   0.95.

## Further reading

- TypeSafe AI, documentation of Jev, the System One model. <https://docs.typesafe.ai>
- `systemone-lite`, an independent open model of the same kind. Its card reports its own limits, including mediocre calibration. <https://huggingface.co/dwidlee/systemone-lite-0.5b>
- Kahneman, *Thinking, Fast and Slow*, Farrar, Straus and Giroux, 2011. Where the name comes from.
- Guo et al., "On calibration of modern neural networks", ICML 2017. ECE and temperature scaling. <https://arxiv.org/abs/1706.04599>
- Kadavath et al., "Language models (mostly) know what they know", 2022. Lettered options and calibration in large models. <https://arxiv.org/abs/2207.05221>
- Clark et al., "BoolQ: exploring the surprising difficulty of natural yes/no questions", NAACL 2019. <https://arxiv.org/abs/1905.10044>
- Wang et al., "HelpSteer2: open-source dataset for training top-performing reward models", 2024. <https://arxiv.org/abs/2406.08673>
- Casanueva et al., "Efficient intent detection with dual sentence encoders", 2020. The Banking77 data. <https://arxiv.org/abs/2003.04807>
- Qwen team, "Qwen2.5 technical report", 2024. <https://arxiv.org/abs/2412.15115>
