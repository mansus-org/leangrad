# 17. Probability, information and likelihood

**Code:** you will use the ops `embed` and `cross_entropy` of
[`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (in Lean: `embed` and `crossEntropy` in
[`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean)).

The perceptron only ever had to answer yes or no. A language model has to say
which of thousands of tokens comes next, and there is rarely one right answer
(after "the", almost anything can follow), so it hedges and gives a probability
to every token. This chapter works out how to grade an answer like that, and the
grade it arrives at is the loss that every model in Part III is trained on. It
is the most mathematical chapter in this part of the book, but it assumes
nothing beyond logarithms and the derivatives of chapter 2.

## Surprise

Say you predict probabilities, and then one thing happens. How wrong you were
depends only on the probability p you gave to what actually happened, and your
**surprise** is

    −log p

In this book, log without a base is always the natural logarithm, ln (base e).
A probability is at most 1, and the logarithm of a number between 0 and 1 is
negative, so the minus sign is there to make the surprise come out positive. It
is 0 if you were certain (p = 1) and grows without limit as p heads for 0, which
makes being sure of the wrong thing infinitely embarrassing. The reason for a
logarithm, rather than something plainer like 1 − p, is that independent
events multiply their probabilities while their surprises should *add*, and a
logarithm turns the one into the other: log(a·b) = log a + log b.

The probability of a text is a product too, with one factor per token:

    p(text) = p(token 1) · p(token 2 | token 1) · p(token 3 | tokens 1, 2) · …

The bar reads "given": p(token 2 | token 1) is the probability of the second
token once you know the first. The tokens of a text are anything but
independent, yet the product holds anyway, as long as each factor is the
probability given everything before it; and those factors happen to be exactly
what a language model computes, one per position. Take −log of the product, and
the surprise of the whole text comes apart into a sum, one term per token:

    −log p(text) = −log p(token 1) − log p(token 2 | token 1) − …

(The sum is also the form that survives in floating point: a product of a
thousand small probabilities underflows to 0, while a sum of a thousand
logarithms is an ordinary number.)

Surprise has units, and they depend on the logarithm. With the natural
logarithm the unit is the **nat**; with log₂ it is the **bit**, and one bit is
the surprise of a fair coin landing either way: −log₂ ½ = 1. Since
log₂ x = ln x / ln 2, you turn nats into bits by dividing by ln 2 ≈ 0.693. I
quote losses in nats, because that is what `np.log` gives you.

To see the underflow and the units on a text of a thousand tokens, each given probability 0.1, save it as `python/mine/surprise.py`:

```python
import numpy as np

p = np.full(1000, 0.1)                           # a text of 1,000 tokens, each given probability 0.1
print("product of the probabilities:", np.prod(p))
print(f"sum of the surprises: {-np.log(p).sum():.1f} nats = {-np.log2(p).sum():.1f} bits")
for chance in (0.5, 0.1, 0.001):
    print(f"p = {chance:<5} surprise {-np.log(chance):.2f} nats, {-np.log2(chance):.2f} bits")
```

```
$ uv run mine/surprise.py
product of the probabilities: 0.0
sum of the surprises: 2302.6 nats = 3321.9 bits
p = 0.5   surprise 0.69 nats, 1.00 bits
p = 0.1   surprise 2.30 nats, 3.32 bits
p = 0.001 surprise 6.91 nats, 9.97 bits
```

The product of the thousand probabilities is 10⁻¹⁰⁰⁰, far below the smallest float64, so numpy returns 0.0; the sum of their surprises is an ordinary 2302.6 nats. A fair coin costs one bit, and every tenfold drop in probability adds 3.32 bits.

## Entropy, cross-entropy, KL

A **distribution** is a list of probabilities, one for each possible outcome,
none negative, adding up to 1. Suppose the truth is a distribution q, so that
token i really comes up with probability q_i, and your model is another
distribution, p, which gives token i the probability p_i.

An average over a distribution weights each outcome by its probability: if
outcome i comes up with probability q_i and costs x_i, the average cost is
Σ q_i x_i, where Σ means "add up over every i". Such an average is called an
**expectation**, written E[x].

The simplest expectation built from surprise is **entropy**, your average
surprise if you predict q itself. Outcome i costs −log q_i, and it comes up a
fraction q_i of the time:

    H(q) = −Σ q_i log q_i

It isn't 0, which seems unfair at first: a fair coin surprises even someone who
knows perfectly well that it is fair, by 1 bit per toss. Entropy is the part of
the surprise that no model can remove.

**Cross-entropy** is your average surprise when you predict p and the truth is
q. The outcomes still come up as q says, but each one is billed at the price
*your* p set:

    H(q, p) = −Σ q_i log p_i

It is never less than H(q), because you can't do better, on average, than
predicting the truth (the proof is a few lines down). The gap between the two
is the **Kullback-Leibler divergence**, and subtracting the two sums term by
term, with log a − log b = log(a / b), gives it a formula of its own:

    KL(q ‖ p) = H(q, p) − H(q) = Σ q_i log(q_i / p_i)  ≥  0

The double bar in KL(q ‖ p) is only punctuation: it separates the two
distributions, and the first, q, is the one whose probabilities weight the sum.

Why can't KL be negative? The curve of log x lies below the straight line
x − 1, which touches it at x = 1 (both have slope 1 there), so log x ≤ x − 1.
Apply this to x = p_i / q_i in every term:

    −KL(q ‖ p)  =  Σ q_i log(p_i / q_i)
                ≤  Σ q_i (p_i / q_i − 1)  =  Σ p_i − Σ q_i  ≤  1 − 1  =  0

(The sums run over the outcomes that can happen, q_i > 0. Their q_i add up to 1,
and their p_i to at most 1.) Equality needs every p_i / q_i to be 1.

So KL is 0 only when p = q, and otherwise it is the price you pay for having
the wrong model. It isn't symmetric: KL(q ‖ p) and KL(p ‖ q) are different
numbers, and a distance would have to be symmetric, so KL isn't one. It also
treats the two kinds of zero differently. It becomes infinite when p says
"impossible" about something that does happen (p_i = 0 where q_i > 0), while
something that never happens (q_i = 0) adds nothing, whatever p said about it.
KL comes back in chapter 23 as the loss that trains the indexer, in chapter 26
as the loss of distillation, and in chapter 27 as a leash.

Take the truth q = (1/2, 1/4, 1/4) and a model that, knowing nothing, guesses
uniformly: p = (1/3, 1/3, 1/3). (Remember that −log ½ is log 2, and −log ¼ is
log 4.)

| | value |
|---|---|
| H(q) = ½·log 2 + ¼·log 4 + ¼·log 4 | 1.040 nats = 1.5 bits |
| H(q, p) = log 3 | 1.099 nats |
| KL(q ‖ p) | 0.059 nats |

The uniform guess pays 0.059 nats per outcome on top of the 1.040 nats of
entropy.

To compute the table's three numbers, and to try the inequality on random models, save it as `python/mine/entropy.py`:

```python
import numpy as np

q, p = np.array([1 / 2, 1 / 4, 1 / 4]), np.full(3, 1 / 3)
entropy = -np.sum(q * np.log(q))
cross = -np.sum(q * np.log(p))
print(f"H(q)      {entropy:.3f} nats = {entropy / np.log(2):.1f} bits")
print(f"H(q, p)   {cross:.3f} nats")
print(f"KL(q||p)  {cross - entropy:.3f} nats")

rng = np.random.default_rng(0)
models = rng.dirichlet(np.ones(3), 100_000)      # 100,000 other models of the three outcomes
kl = -(q * np.log(models)).sum(axis=1) - entropy
print(f"of {len(kl):,} random models, the smallest KL is {kl.min():.1e} and {np.sum(kl < 0)} are below 0")
```

```
$ uv run mine/entropy.py
H(q)      1.040 nats = 1.5 bits
H(q, p)   1.099 nats
KL(q||p)  0.059 nats
of 100,000 random models, the smallest KL is 1.5e-06 and 0 are below 0
```

The first three lines are the table. The last tries KL ≥ 0 on 100,000 random models of the three outcomes: none comes out below 0, and the closest to q has a KL of 1.5·10⁻⁶.

## The two directions of KL

When the model is perfect, KL(q ‖ p) and KL(p ‖ q) are both 0, and the order
of the arguments looks like pedantry. It matters as soon as the model can't be
perfect. Old Faithful, a geyser in Yellowstone, erupts at irregular intervals,
and the waits between its eruptions have two peaks: short waits of around 54
minutes and long ones of around 80. The data set below, which comes with R
(Härdle, 1991), holds 272 of them. Suppose the model is a single bump that can
only choose its centre and its width. Which bump is best?
Save as `python/mine/twokl.py` (it downloads 4 KB the first time):

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/faithful.csv"
data = Path(__file__).with_name("faithful.csv")
if not data.exists():
    urlretrieve(URL, data)
wait = np.loadtxt(data, delimiter=",", skiprows=1, usecols=2)      # minutes between eruptions
x = np.arange(40, 101)                                              # the outcomes: 40 to 100 minutes
q = np.array([np.sum(wait == v) for v in x]) / len(wait) + 1e-12   # the truth: how often each wait happened

def bump(center, width):
    p = np.exp(-(((x - center) / width) ** 2) / 2) + 1e-12
    return p / p.sum()

kl = lambda a, b: np.sum(a * np.log(a / b))
valley = (x >= 62) & (x <= 70)
models = [(c, w) for c in range(40, 101) for w in np.arange(1, 30.5, 0.5)]   # the model has one peak
for name, cost in (("KL(q || p)", lambda p: kl(q, p)), ("KL(p || q)", lambda p: kl(p, q))):
    c, w = min(models, key=lambda m: cost(bump(*m)))
    print(f"smallest {name}: center {c}, width {w}, chance of a wait from 62 to 70 minutes: {bump(c, w)[valley].sum():.3f}")
print(f"in the data: {q[valley].sum():.3f}")
```

The outcomes are the whole minutes from 40 to 100, and the truth q is how often
each wait happened. The program tries every centre and 59 widths, and keeps the
bump with the smallest KL in each direction. (The `1e-12` keeps every
probability above 0, so that no KL comes out infinite.)

```
$ uv run mine/twokl.py
smallest KL(q || p): center 71, width 15.5, chance of a wait from 62 to 70 minutes: 0.229
smallest KL(p || q): center 79, width 5.0, chance of a wait from 62 to 70 minutes: 0.044
in the data: 0.088
```

The two "best" bumps have little in common. The first direction, KL(q ‖ p),
averages over what *really* happens: its weights are the q_i. Missing something
that happens is punished without limit, so the bump stretches until it covers
both peaks, and pays for that by putting 23% of its probability on waits from 62
to 70 minutes, the valley between the peaks, where the geyser waited only 8.8%
of the time. The second, KL(p ‖ q), averages over what *the model* does: its
weights are the p_i. Now the punishment falls on predicting waits that never
happen, while leaving some out costs nothing, so the bump chooses one peak, the
long waits, sits on it with a narrow width of 5, and forgets the short waits
altogether.

The book needs both directions, because they answer different questions.
Training on text uses the first, since the text is a sample of q and the model
is scored on it. So does the distillation of chapter 26, where a small
student that can't be as precise as its teacher spreads itself out rather than
leaving things out. The leash of chapter 27 is the second: there the samples
come from the model, and each one is charged for being something the pretrained
model wouldn't say. Under that charge, forgetting most of what the pretrained
model *could* say costs little, and you will watch models take the bargain.

## Maximum likelihood is the loss we already have

All of this assumed that we know the truth q, and we never do. What we have is
a text. The probability that a model gives to the data we actually saw is
called its **likelihood**, and the natural choice, with nothing else to go on,
is the model that makes it largest: **maximum likelihood**. For a text, the
likelihood is the product of next-token probabilities from the start of this
chapter. None of the steps that turn it into a loss changes which model comes
out best. Take its logarithm, which doesn't move the maximum (a larger number
always has a larger logarithm); flip the sign, so that the maximum becomes a
minimum, as a loss needs; and divide by the number n of predictions, which
doesn't move it either:

    loss = −(1/n) Σ_t log p(token t+1 | tokens up to t)

This is the average surprise over the text, and it is the cross-entropy between
the data and the model. To see why, treat the text as samples drawn from q. In
a long text, token i turns up about a fraction q_i of the time, so the average
of −log p over the text comes close to −Σ q_i log p_i = H(q, p). (With context,
the same holds at each position, for the distributions of the next token given
what came before.)

Making the data likely, being surprised as little as possible and getting close
to the truth in KL are therefore one instruction: the entropy of the truth
doesn't depend on the model, so minimizing the cross-entropy minimizes the KL
as well. And since the minimum is at p = q, a model gains nothing by sounding
more certain, or less, than the truth warrants; chapter 29 relies on that.

The same reasoning explains a loss you may have met in other books, which score
yes-or-no answers with −log p if the answer is yes and −log(1 − p) if it is no,
where this book used the squared error. A model that says yes with probability
p says no with probability 1 − p, so this is the surprise at the answer that
came. (Chapter 1's squared error comes out of the same recipe, from a different
assumption about the data: that the targets are the truth plus bell-shaped
noise.)

## From scores to probabilities

A model produces arbitrary scores z, of any size and either sign, called the
**logits**, and **softmax** turns them into probabilities:

    p_i = e^(z_i) / Σ_j e^(z_j)

The exponential does half the job: e^z is positive for every z, and grows with
z, so a larger logit always gets a larger probability. Dividing by the sum does
the other half and makes the probabilities add up to 1. Adding the same number
c to every logit multiplies the top and the bottom of the fraction by e^c,
which cancels, so only the differences between logits matter (chapter 18 uses
this to keep the exponentials from overflowing). Softmax comes back in
chapter 19, where it turns attention scores into weights, and in chapter 22,
where sampling divides the logits by a temperature first.

With softmax in place, the loss for the right token y is
−log p_y = −z_y + log Σ_j e^(z_j), because the logarithm of a fraction is the
difference of the logarithms and log e^(z_y) = z_y. Take the derivative with
respect to each z_i. The first term gives −1 if i = y and 0 otherwise. For the
second, the derivative of log u is 1/u times the derivative of u, and in the
sum only e^(z_i) depends on z_i, with derivative e^(z_i). So the second term
gives e^(z_i) / Σ_j e^(z_j), which is p_i again:

    ∂loss/∂z = p − onehot(y)

Here onehot(y) is the vector with a 1 at position y and 0 everywhere else. In
words, the gradient is *what you predicted, minus what happened*. If the model
said 0.7 for the right token, its logit is pushed up by 0.3, and every other
logit is pushed down by whatever probability it had been given. Nothing
saturates the way it did in chapter 2: a confidently wrong answer gets a
gradient near 1, where a sigmoid behind a squared error would have given it one
near 0. That is why language models use the cross-entropy and not the squared
error.

To check the gradient by nudging, and to see what saturation does to the squared error, save it as `python/mine/softmax.py`:

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z, right = np.array([2.0, 0.5, -1.0, 0.0]), 0
loss = lambda z: -np.log(softmax(z)[right])
nudged = [(loss(z + e) - loss(z - e)) / 2e-5 for e in 1e-5 * np.eye(4)]
print("p            ", softmax(z).round(4))
print("p - onehot   ", (softmax(z) - np.eye(4)[right]).round(4))
print("by nudging   ", np.round(nudged, 4))
print("same p after adding 100 to every logit:", np.allclose(softmax(z), softmax(z + 100)))

s = 1 / (1 + np.exp(8.0))                        # a sigmoid that says yes with probability 0.0003; the answer is yes
print(f"sure and wrong: squared error gives {(s - 1) * s * (1 - s):.4f}, cross-entropy gives {s - 1:.4f}")
```

```
$ uv run mine/softmax.py
p             [0.7101 0.1584 0.0354 0.0961]
p - onehot    [-0.2899  0.1584  0.0354  0.0961]
by nudging    [-0.2899  0.1584  0.0354  0.0961]
same p after adding 100 to every logit: True
sure and wrong: squared error gives -0.0003, cross-entropy gives -0.9997
```

The formula `p − onehot` and the nudged slopes agree to the four digits printed. Adding 100 to every logit leaves the probabilities as they were, which is why `softmax` can subtract the largest logit first. The last line is the contrast with chapter 2: a model that says yes with probability 0.0003 when the answer is yes gets a gradient of −0.0003 under the squared error, which has all but stopped listening, and −0.9997 under the cross-entropy.

## The gradient of an average you can only sample

Chapter 27 needs one more tool, and it is easier to meet here than in the
middle of reinforcement learning. Suppose tokens are drawn from the model's own
p, each earns a reward r_i, and we want to raise the average reward Σ p_i r_i,
the expectation E[r]. The rewards don't depend on the model's parameters, so
the gradient of that average is Σ r_i ∇p_i, where ∇ is the gradient with
respect to the parameters (chapter 2). With a huge vocabulary we can't compute
the sum, only draw samples. (In chapter 27 an outcome is a whole generated
text, and the possible texts are far too many to list.) But the derivative of a
logarithm is ∇log p_i = ∇p_i / p_i, so ∇p_i = p_i ∇log p_i, and

    ∇ Σ p_i r_i = Σ p_i · r_i ∇log p_i = average of r · ∇log p over samples

The middle sum is an expectation over p, so samples drawn from p estimate it,
the way a text estimates the cross-entropy. The recipe, then: draw tokens,
multiply each one's ∇log p by its reward, and average. This **log-derivative
trick** turns a wish ("make good outcomes likely") into something a tape can
compute, because −log p is the cross-entropy of the drawn token, and the tape
already computes that gradient.

You may also subtract any constant b from every reward without changing what
the samples average to, because what b adds is

    −b · Σ p_i ∇log p_i  =  −b · Σ ∇p_i  =  −b · ∇(Σ p_i)  =  −b · ∇1  =  0

since the probabilities always add up to 1, whatever the parameters; in the
notation of expectations, E[∇log p] = 0. Such a constant is called a
**baseline**. A well-chosen one makes the sample average much less noisy, and
chapter 27 measures by how much when it builds the policy gradient on this.

Four tokens are few enough to work out the exact gradient and compare it with sampled estimates; save it as `python/mine/logderiv.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
z = np.array([1.0, 0.0, -1.0, 2.0])              # logits of four tokens
r = np.array([1.0, 3.0, 0.0, 2.0])               # the reward of each token; it does not depend on z
p = np.exp(z) / np.exp(z).sum()
exact = p * (r - p @ r)                          # the gradient of sum(p * r) with respect to z, worked out

def estimate(samples, baseline):
    tokens = rng.choice(4, samples, p=p)
    dlogp = np.eye(4)[tokens] - p                # the gradient of log p(token) with respect to z
    return ((r[tokens] - baseline)[:, None] * dlogp).mean(axis=0)

if __name__ == "__main__":
    print("exact       ", exact.round(3))
    for baseline in (0.0, p @ r):
        runs = np.array([estimate(100, baseline) for _ in range(2000)])
        error = np.sqrt(np.mean(np.sum((runs - exact) ** 2, axis=1)))
        print(f"baseline {baseline:.2f}: average of 2000 estimates {runs.mean(axis=0).round(3)}, typical error {error:.3f}")
```

```
$ uv run mine/logderiv.py
exact        [-0.186  0.106 -0.057  0.138]
baseline 0.00: average of 2000 estimates [-0.186  0.105 -0.057  0.138], typical error 0.131
baseline 1.79: average of 2000 estimates [-0.186  0.104 -0.057  0.139], typical error 0.063
```

The gradient is taken with respect to the logits, where ∇log p of a drawn token is onehot minus p, the formula of the last section. Averaged over 2,000 estimates, both versions land on the exact gradient, as the trick promises. A single estimate from 100 samples is off by 0.131 without a baseline and by 0.063 with the average reward subtracted: the same answer on average, with half the noise.

<!-- figure: c17-baseline | The first entry of the gradient, estimated 2,000 times from 100 samples each. Both piles are centred on the exact value (the line); subtracting the average reward as a baseline narrows the pile. -->

## Build it: the smallest language model

A **bigram** model predicts each character from the one before it. You can make
one by counting or by learning, and the program below does both on the same
text so that we can compare them: the opening of Charles Dickens's *A Tale of
Two Cities* (1859), lower-cased, a sentence that repeats itself on purpose and
so gives a table of pairs something to find. Save as `python/mine/counts.py`:

```python
import numpy as np
from leangrad import Tape, cpu, grad

text = ("it was the best of times, it was the worst of times, it was the age of wisdom, "   # Dickens, 1859
        "it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity, ")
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
170 pairs, 22 characters
uniform guess    3.0910 nats
letter frequency 2.6619 nats
pair counts      1.1619 nats
after 't': {' ': 0.47, 'h': 0.35, 'i': 0.12, 'y': 0.06}
step    0   3.0910 nats
largest gradient difference 7.8e-18
step  100   1.2320 nats
step 1000   1.1673 nats
step 3000   1.1636 nats
```

A uniform guess, which knows nothing, costs ln 22 = 3.09 nats per character.
Knowing how often each letter occurs saves a little (2.66 nats), and knowing
the previous character saves a lot (1.16). After a t, the table has learned
that a space comes next 47% of the time ("it", "best", "worst") and an h 35% of
the time ("the").

The counted table is the maximum-likelihood answer: no table of bigram
probabilities does better on this text. To see why, group the loss by the
previous character. Each row of the table appears only in its own group, so the
rows can be chosen one at a time. A group, averaged over its own pairs, is a
cross-entropy between the counted frequencies of what came next and that
character's row, and since KL ≥ 0 it is smallest when the row equals the
frequencies. Gradient descent was told nothing about counting, and it walks to
the same number anyway: 1.1636 nats at step 3000, against 1.1619 for the
counts. It approaches it without ever arriving, because a pair that never
occurs should get probability 0, and softmax would need a logit of −∞ for that.

At step 0 every logit is 0, so the model predicts 1/22 for every character,
which is why its loss of 3.0910 nats equals the uniform guess. The program
builds "what you predicted, minus what happened" by hand from that same uniform
prediction, and the tape's gradient matches it: the largest difference between
the two is 7.8e-18, rounding in the last of the sixteen or so digits a float64
keeps.

Small as it is, the second half of the program *is* a language model, trained
the way the big ones are. Everything that follows replaces its one table,
`embed(W, x)`, with a function that can look further back than one character.
(Tables have a way of coming back; chapter 24 puts one inside a large model.)

Don't be too impressed by the 1.16 nats, though. I measured it on the very text
the table was counted from, and on new text a single pair the table never saw
would cost infinite surprise. Exercise 3 tries one fix, and chapter 21 comes
back to the problem.

## Fill in the code

Softmax and cross-entropy as `mine/softmax.py` has them, plus the gradient
this chapter derived: the probabilities minus the one-hot answer. The checks
include logits of 1,000, which a softmax that skips subtracting the largest
turns into nan.

```python exercise=softmax file=mine/ex_softmax.py
import numpy as np

def softmax(z):
    """Probabilities from logits. Adding one number to every logit changes
    nothing, so subtract the largest first: then nothing overflows."""
    e = ___
    return ___

def cross_entropy(z, right):
    """Minus the log of the probability given to the right answer."""
    return ___

def gradient(z, right):
    """d cross_entropy / dz: the probabilities minus the one-hot answer."""
    return ___

if __name__ == "__main__":
    z = np.array([2.0, 0.5, -1.0, 0.0])
    print(softmax(z).round(4), cross_entropy(z, 0), gradient(z, 0).round(4))
```

```python check=softmax
import numpy as np
from ex_softmax import cross_entropy, gradient, softmax

z = np.array([2.0, 0.5, -1.0, 0.0])

def test_probabilities_add_up_to_1():
    p = softmax(z)
    assert np.all(p > 0) and abs(p.sum() - 1) < 1e-12

def test_it_is_the_softmax():
    assert np.allclose(softmax(z), np.exp(z) / np.exp(z).sum())

def test_large_logits_are_fine():
    with np.errstate(over="raise", invalid="raise"):
        assert np.allclose(softmax(z + 1000), softmax(z))

def test_cross_entropy():
    assert np.isclose(cross_entropy(z, 1), -np.log(np.exp(0.5) / np.exp(z).sum()))

def test_the_gradient_matches_nudging():
    h = 1e-6
    nudged = [(cross_entropy(z + e, 2) - cross_entropy(z - e, 2)) / (2 * h) for e in h * np.eye(4)]
    assert np.allclose(gradient(z, 2), nudged, atol=1e-8)
```

```python solution=softmax
import numpy as np

def softmax(z):
    """Probabilities from logits. Adding one number to every logit changes
    nothing, so subtract the largest first: then nothing overflows."""
    e = np.exp(z - z.max())
    return e / e.sum()

def cross_entropy(z, right):
    """Minus the log of the probability given to the right answer."""
    return -np.log(softmax(z)[right])

def gradient(z, right):
    """d cross_entropy / dz: the probabilities minus the one-hot answer."""
    return softmax(z) - np.eye(len(z))[right]

if __name__ == "__main__":
    z = np.array([2.0, 0.5, -1.0, 0.0])
    print(softmax(z).round(4), cross_entropy(z, 0), gradient(z, 0).round(4))
```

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
   chapter 2's (p − y)·p·(1 − p): what happened to the factor that vanishes?

## Further reading

- Shannon, "A mathematical theory of communication", *Bell System Technical Journal* 27, 1948. Entropy, and the first bigram models of English. <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>
- Kullback and Leibler, "On information and sufficiency", *Annals of Mathematical Statistics* 22, 1951. <https://doi.org/10.1214/aoms/1177729694>
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 6, "Deep Feedforward Networks": section 6.2 derives softmax outputs and the cross-entropy loss. <https://www.deeplearningbook.org/contents/mlp.html>
