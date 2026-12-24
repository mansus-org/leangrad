# 17. Probability, information and likelihood

**Code:** you will use the ops `embed` and `cross_entropy` of
[`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (in Lean: `embed` and `crossEntropy` in
[`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean)).

The perceptron answered yes or no. A language model has to say which of
thousands of tokens comes next, and there is rarely one right answer: after
"the" almost anything can follow. So it answers with a probability for every
token. This chapter explains how to score such an answer, which gives the loss
that every model in Part III is trained on.

## Surprise

You predict probabilities, then one thing happens. How wrong were you? Look at
the probability p you had given to what happened. Your **surprise** is

    −log p

It is 0 if you were certain (p = 1) and grows without limit as p goes to 0. Why
a logarithm, and not simply 1 − p? Because independent events multiply their
probabilities, and we want their surprises to *add*. The probability of a text
is

    p(text) = p(token 1) · p(token 2 | token 1) · p(token 3 | tokens 1, 2) · …

so its surprise is a sum with one term per token. A sum also survives in floating point,
where a product of a thousand small probabilities underflows to 0.

With the natural logarithm the unit is the **nat**; with log₂ it is the **bit**.
One bit is the surprise of a fair coin.

## Entropy, cross-entropy, KL

Suppose the truth is a distribution q: token i really comes up with
probability q_i. Three averages matter.

**Entropy** is your average surprise if you predict q itself:

    H(q) = −Σ q_i log q_i

It isn't 0. A fair coin surprises even someone who knows that it is fair.
Entropy is the part of the surprise that no model can remove.

**Cross-entropy** is your average surprise if you predict p while the truth is
q:

    H(q, p) = −Σ q_i log p_i

It is never less than H(q): you can't do better, on average, than predicting the
truth. The difference is the **Kullback-Leibler divergence**:

    KL(q ‖ p) = H(q, p) − H(q) = Σ q_i log(q_i / p_i)  ≥  0

It is 0 only when p = q, and it is the price of having the wrong model. Keep
two things in mind. It isn't symmetric: KL(q ‖ p) and KL(p ‖ q) differ. And it
becomes infinite when p says "impossible" about something that does happen. KL
returns twice: as a leash in chapter 25 and as the loss in chapter 27.

An example, with the truth q = (1/2, 1/4, 1/4) and a model that guesses
uniformly, p = (1/3, 1/3, 1/3):

| | value |
|---|---|
| H(q) = ½·log 2 + ¼·log 4 + ¼·log 4 | 1.040 nats = 1.5 bits |
| H(q, p) = log 3 | 1.099 nats |
| KL(q ‖ p) | 0.059 nats |

## The two directions of KL

KL(q ‖ p) and KL(p ‖ q) are both 0 when the model is perfect. The difference
shows when it can't be. Suppose the truth has two peaks, and our model is a
single bump that can only choose its center and its width. Which bump is best?
Save as `python/mine/twokl.py`:

```python
import numpy as np

x = np.arange(41)
def bump(center, width):
    p = np.exp(-(((x - center) / width) ** 2) / 2) + 1e-12
    return p / p.sum()

q = 0.5 * bump(10, 2) + 0.5 * bump(30, 2)        # the truth has two peaks
kl = lambda a, b: np.sum(a * np.log(a / b))

models = [(c, w) for c in range(41) for w in np.arange(1, 16, 0.5)]   # the model has only one
for name, cost in (("KL(q || p)", lambda p: kl(q, p)), ("KL(p || q)", lambda p: kl(p, q))):
    c, w = min(models, key=lambda m: cost(bump(*m)))
    p = bump(c, w)
    print(f"smallest {name}: center {c}, width {w}, chance of a value from 17 to 23: {p[17:24].sum():.3f}")
print(f"under the truth: {q[17:24].sum():.3f}")
```

```
$ uv run mine/twokl.py
smallest KL(q || p): center 20, width 14.0, chance of a value from 17 to 23: 0.230
smallest KL(p || q): center 10, width 2.0, chance of a value from 17 to 23: 0.001
under the truth: 0.001
```

Two "best" answers, and they have nothing in common.

- **KL(q ‖ p)** averages over what *really* happens. Missing something that
  happens is punished without limit, so the bump stretches over both peaks. The
  price is that it puts 23% of its probability in the valley, where almost
  nothing ever happens. It **covers**.
- **KL(p ‖ q)** averages over what *the model* does. Doing something that never
  happens is punished; leaving something out isn't. So the bump settles on one
  peak and forgets the other. It **chooses**.

Neither is right or wrong. Training on text uses the first: the text is a sample
of q, and we score the model on it. So does the distillation of chapter 27, and
a small student that can't be as precise as its teacher spreads out rather than
leaves things out. The leash of chapter 25 is the second: samples come from the
model, and each one is charged for being something the pretrained model wouldn't
say. There, forgetting most of what the pretrained model could say costs little,
and you will see models do it.

## Maximum likelihood is the loss we already have

We don't know the truth q. We have a text. The natural choice is the model that
makes the text we saw most probable: **maximum likelihood**. Take the
logarithm, which doesn't move the maximum, flip the sign and divide by the
number of tokens:

    loss = −(1/n) Σ_t log p(token t+1 | tokens up to t)

This is the average surprise over the text, the cross-entropy between the data
and the model. Three descriptions of one number: *make the data likely*, *be
surprised as little as possible*, *get close to the truth in KL*. The entropy
of the truth doesn't depend on the model, so minimizing the cross-entropy also
minimizes the KL.

It also explains the loss for yes-or-no answers that many books use in place of
our squared error: −log p if the answer is yes, −log(1 − p) if it is no.

## From scores to probabilities

A model produces arbitrary numbers z, the **logits**. **Softmax** makes them
probabilities:

    p_i = e^(z_i) / Σ_j e^(z_j)

Then the loss for the right token y is −log p_y = −z_y + log Σ_j e^(z_j). Take
the derivative with respect to each z_i. The first term gives −1 if i = y and 0
otherwise. The second gives e^(z_i) / Σ_j e^(z_j), which is p_i again:

    ∂loss/∂z = p − onehot(y)

*What you predicted, minus what happened.* If the model said 0.7 for the right
token, its logit is pushed up by 0.3, and all others are pushed down by what
they had been given. Nothing saturates as it did in chapter 7: a confident
wrong answer gives a gradient near 1, not near 0. This is why language models
use the cross-entropy and not the squared error.

## The gradient of an average you can only sample

One more tool, for chapter 25. Suppose tokens are drawn from the model's own p,
each earns a reward r_i, and we want to raise the average reward Σ p_i r_i. Its
gradient is Σ r_i ∇p_i. With a huge vocabulary we can't compute the sum, only
draw samples. But ∇p_i = p_i ∇log p_i (the derivative of a logarithm,
rearranged), so

    ∇ Σ p_i r_i = Σ p_i · r_i ∇log p_i = average of r · ∇log p over samples

Draw tokens, multiply each one's ∇log p by its reward, average. This
**log-derivative trick** turns "make good outcomes likely" into something a
tape can do. And as the gradient of Σ p_i = 1 is 0, we may subtract any
constant from the reward without changing the average. A well-chosen constant
makes it much less noisy.

## Build it: the smallest language model

A **bigram** model predicts each character from the one before it. It can be
built in two ways: count, or learn. Save as `python/mine/counts.py`:

```python
import numpy as np
from leangrad import Tape, cpu, grad

text = "the tape is data and the data is on the tape and the tape is read in reverse "
alphabet = sorted(set(text))
V = len(alphabet)
ids = np.array([alphabet.index(c) for c in text])
now, then = ids[:-1], ids[1:]                    # each character and the one after it
n = len(now)

# 1. Count which character follows which.
counts = np.zeros((V, V))
for a, b in zip(now, then):
    counts[a, b] += 1
p = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
single = np.bincount(then, minlength=V) / n
print(f"{n} pairs, {V} characters")
print(f"uniform guess    {np.log(V):.4f} nats")
print(f"letter frequency {-np.log(single[then]).mean():.4f} nats")
print(f"pair counts      {-np.log(p[now, then]).mean():.4f} nats")
row = p[alphabet.index("t")]
print("after 't':", {alphabet[i]: round(float(row[i]), 2) for i in np.argsort(-row)[:4] if row[i] > 0})

# 2. Learn the same table by gradient descent on the cross-entropy.
t = Tape()
W = t.param("W", (V, V))                         # row a: one logit per possible next character
x, y = t.input("x", (n,)), t.input("y", (n,))
logits = t.embed(W, x)                           # look up the row of the current character
loss = t.scale(1 / n, t.sum(t.cross_entropy(logits, y)))
(dW,) = grad(t, loss, [W])
w = np.zeros((V, V))
for step in range(3001):
    out = cpu.run(t, {"W": w, "x": now, "y": then})
    if step in (0, 100, 1000, 3000):
        print(f"step {step:4d}   {out[loss]:.4f} nats")
    if step == 0:                                # softmax minus one-hot, averaged, by hand
        by_hand = np.zeros((V, V))
        for a, b in zip(now, then):
            by_hand[a] += (np.full(V, 1 / V) - np.eye(V)[b]) / n
        print(f"largest gradient difference {abs(by_hand - out[dW]).max():.1e}")
    w = w - 10.0 * out[dW]
```

```
$ uv run mine/counts.py
76 pairs, 13 characters
uniform guess    2.5649 nats
letter frequency 2.2928 nats
pair counts      0.9441 nats
after 't': {'a': 0.56, 'h': 0.44}
step    0   2.5649 nats
largest gradient difference 0.0e+00
step  100   0.9701 nats
step 1000   0.9464 nats
step 3000   0.9449 nats
```

- Knowing nothing costs ln 13 = 2.56 nats per character. Knowing how common each
  letter is saves a little. Knowing the previous character saves a lot.
- The counted table is the maximum-likelihood answer: no table of
  bigram probabilities does better on this text. Gradient descent, which was
  told nothing about counting, walks to the same number.
- It approaches it but never arrives. A pair that never occurs has probability
  0, and softmax needs a logit of −∞ for that.
- At step 0 the gradient on the tape is exactly "what you predicted, minus what
  happened".

The second half of the program *is* a language model, trained as the big ones
are. Everything that follows replaces its one table, `embed(W, x)`, with a
function that can look further back than one character.

Don't be too impressed by 0.94 nats: we measured it on the text we counted. On
new text, a pair we never saw would cost infinite surprise. Chapter 21 comes
back to this.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-17).

- **P1.** A coin lands heads with probability ¾. A model says ½. Compute the
  entropy of the coin, the cross-entropy of the model and the KL divergence, in
  bits.
- **P2.** The scores are z = (0, ln 2, 0). Compute the softmax, the loss if the
  right answer is the first option, and the gradient of that loss with respect to
  z. Why do the gradient's entries add up to 0?
- **I1.** Check P2's gradient by nudging each score.

## Exercises

1. Compute KL(p ‖ q) for the example with (1/2, 1/4, 1/4). Is it the same as
   KL(q ‖ p)?
2. Predict each character from the *two* before it (a table with 169 rows). How
   far does the loss fall on this text? Is that a better model?
3. Give the counts a head start of 1 for every pair ("add-one smoothing"). What
   does it cost on the training text? What does it save on a new sentence?
4. Derive ∂loss/∂z for the yes-or-no loss with p = σ(z). Compare it with
   chapter 7's (p − y)·p·(1 − p): what happened to the factor that vanishes?

## Further reading

- Shannon, "A mathematical theory of communication", *Bell System Technical Journal* 27, 1948. Entropy, and the first bigram models of English. <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>
- Kullback and Leibler, "On information and sufficiency", *Annals of Mathematical Statistics* 22, 1951. <https://doi.org/10.1214/aoms/1177729694>
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 6, "Deep Feedforward Networks": section 6.2 derives softmax outputs and the cross-entropy loss. <https://www.deeplearningbook.org/contents/mlp.html>
