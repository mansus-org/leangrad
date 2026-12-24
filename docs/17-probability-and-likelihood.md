# 17. Probability, information and likelihood

**Code:** you will use the ops `embed` and `cross_entropy` of
[`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (in Lean: `embed` and `crossEntropy` in
[`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean)).

The perceptron only ever had to answer yes or no. A language model has to say
which of thousands of tokens comes next, and there is rarely one right answer
(after "the", almost anything can follow), so it hedges: it gives a probability
to every token. How do you grade an answer like that? This chapter works it out,
and the grade it arrives at is the loss that every model in Part III is trained
on. It is the most mathematical chapter in this part of the book, but it
assumes nothing beyond logarithms and the derivatives of chapter 2.

## Surprise

Say you predict probabilities, and then one thing happens. How wrong were you?
The only number that matters is the probability p you gave to what actually
happened, and your **surprise** is

    −log p

In this book, log without a base is always the natural logarithm, ln (base e).
A probability is at most 1, and the logarithm of a number between 0 and 1 is
negative, so the minus sign is there to make the surprise come out positive. It
is 0 if you were certain (p = 1) and grows without limit as p heads for 0:
being sure of the wrong thing is infinitely embarrassing. But why a logarithm,
and not something plainer like 1 − p? Because independent events multiply their
probabilities, and we want their surprises to *add*, which is the one trick
logarithms are famous for: log(a·b) = log a + log b.

A text shows why that matters. Its probability is a product with one factor per
token:

    p(text) = p(token 1) · p(token 2 | token 1) · p(token 3 | tokens 1, 2) · …

The bar reads "given": p(token 2 | token 1) is the probability of the second
token once you know the first. The tokens of a text are anything but
independent, yet the product holds anyway, as long as each factor is the
probability given everything before it; and those factors happen to be exactly
what a language model computes, one per position. Take −log of the product, and
the surprise of the whole text comes apart into a sum, one term per token:

    −log p(text) = −log p(token 1) − log p(token 2 | token 1) − …

(The sum has a second, more practical virtue: it survives in floating point. A
product of a thousand small probabilities underflows to 0, while a sum of a
thousand logarithms is an ordinary number.)

Surprise has units, and they depend on the logarithm. With the natural
logarithm the unit is the **nat**; with log₂ it is the **bit**, and one bit is
the surprise of a fair coin landing either way: −log₂ ½ = 1. Since
log₂ x = ln x / ln 2, you turn nats into bits by dividing by ln 2 ≈ 0.693. I
quote losses in nats, because that is what `np.log` gives you.

## Entropy, cross-entropy, KL

A **distribution** is a list of probabilities, one for each possible outcome,
none negative, adding up to 1. Suppose the truth is a distribution q, so that
token i really comes up with probability q_i, and your model is another
distribution, p, which gives token i the probability p_i.

An average over a distribution weights each outcome by its probability. If
outcome i comes up with probability q_i and costs x_i, the average cost is
Σ q_i x_i, where Σ means "add up over every i". Such a probability-weighted
average is called an **expectation**, written E[x], and the three quantities
in this section are all expectations built from surprise.

The simplest is **entropy**, your average surprise if you predict q itself.
Outcome i costs −log q_i, and it comes up a fraction q_i of the time:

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
(Which one comes first matters a great deal, as the next section shows.)

Why can't it be negative? The proof needs one fact about logarithms. The curve
of log x lies below the straight line x − 1, which touches it at x = 1 (both
have slope 1 there), so log x ≤ x − 1. Apply this to x = p_i / q_i in every
term:

    −KL(q ‖ p)  =  Σ q_i log(p_i / q_i)
                ≤  Σ q_i (p_i / q_i − 1)  =  Σ p_i − Σ q_i  ≤  1 − 1  =  0

(The sums run over the outcomes that can happen, q_i > 0. Their q_i add up to 1,
and their p_i to at most 1.) Equality needs every p_i / q_i to be 1.

So KL is 0 only when p = q, and otherwise it is the price you pay for having
the wrong model. It has two habits worth knowing before they bite. It isn't
symmetric, so KL(q ‖ p) and KL(p ‖ q) are different numbers (a distance would
have to be symmetric, so don't think of it as one). And it is unforgiving in
one direction only: it becomes infinite when p says "impossible" about
something that does happen (p_i = 0 where q_i > 0), while something that never
happens (q_i = 0) adds nothing, whatever p said about it.
You will meet KL three more times: as the loss that trains the indexer of
chapter 23, as a leash in chapter 25, and as the loss in chapter 27.

Here are the three numbers for a small case. The truth is q = (1/2, 1/4, 1/4),
and the model, knowing nothing, guesses uniformly: p = (1/3, 1/3, 1/3).
(Remember that −log ½ is log 2, and −log ¼ is log 4.)

| | value |
|---|---|
| H(q) = ½·log 2 + ¼·log 4 + ¼·log 4 | 1.040 nats = 1.5 bits |
| H(q, p) = log 3 | 1.099 nats |
| KL(q ‖ p) | 0.059 nats |

## The two directions of KL

When the model is perfect, KL(q ‖ p) and KL(p ‖ q) are both 0, and worrying
about the order looks like pedantry. It stops looking like pedantry the moment
the model can't be perfect. Suppose the truth has two peaks, and our model is a
single bump that can only choose its centre and its width. Which bump is best?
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

The outcomes are the whole numbers 0 to 40. The program tries every centre and
30 widths, and keeps the bump with the smallest KL in each direction. (The
`1e-12` keeps every probability above 0, so that no KL comes out infinite.)

```
$ uv run mine/twokl.py
smallest KL(q || p): center 20, width 14.0, chance of a value from 17 to 23: 0.230
smallest KL(p || q): center 10, width 2.0, chance of a value from 17 to 23: 0.001
under the truth: 0.001
```

Two "best" answers, with nothing in common.

The first direction, KL(q ‖ p), averages over what *really* happens: its
weights are the q_i. Missing something that happens is punished without limit,
so the bump stretches until it covers both peaks, and pays for that by putting
23% of its probability in the valley, where almost nothing ever happens. It
**covers**. The second, KL(p ‖ q), averages over what *the model* does: its
weights are the p_i. Now the punishment falls on doing something that never
happens, while leaving something out costs nothing, so the bump settles on one
peak and forgets the other. It **chooses**.

Neither direction is wrong; they answer different questions, and the book needs
both. Training on text uses the first, since the text is a sample of q and we
score the model on it. So does the distillation of chapter 27, where a small
student that can't be as precise as its teacher spreads itself out rather than
leaving things out. The leash of chapter 25 is the second: there the samples
come from the model, and each one is charged for being something the pretrained
model wouldn't say. Under that charge, forgetting most of what the pretrained
model *could* say costs little, and you will watch models take the bargain.

## Maximum likelihood is the loss we already have

All of this assumed that we know the truth q, and we never do. What we have is
a text. The probability that a model gives to the data we actually saw is
called its **likelihood**, and the natural choice, with nothing else to go on,
is the model that makes it largest: **maximum likelihood**. For a text, the
likelihood is the product of next-token probabilities from the start of this
chapter, and it takes three harmless steps to turn it into a loss. Take its
logarithm, which doesn't move the maximum (a larger number always has a larger
logarithm); flip the sign, so that the maximum becomes a minimum, as a loss
needs; and divide by the number n of predictions, which doesn't move it either:

    loss = −(1/n) Σ_t log p(token t+1 | tokens up to t)

This is the average surprise over the text, which makes it the cross-entropy
between the data and the model. Why the cross-entropy? Think of the text as
samples drawn from q. In a long text, token i turns up about a fraction q_i of
the time, so the average of −log p over the text comes close to
−Σ q_i log p_i = H(q, p). (With context, the same holds at each position, for
the distributions of the next token given what came before.)

So one number wears three hats. Making the data likely, being surprised as
little as possible and getting close to the truth in KL are the same
instruction, given three times in different words. (The entropy of the truth
doesn't depend on the model, so minimizing the cross-entropy minimizes the KL
as well.) And since the minimum is at p = q, a model gains nothing by sounding
more certain, or less, than the truth warrants; chapter 29 relies on that.

The same reasoning explains a loss you may have met in other books, which score
yes-or-no answers with −log p if the answer is yes and −log(1 − p) if it is no,
where this book used the squared error. A model that says yes with probability
p says no with probability 1 − p, so this is the surprise at the answer that
came. (Chapter 1's squared error falls out of the same reasoning, once you
assume that the targets are the truth plus bell-shaped noise. Maximum
likelihood is a machine that turns assumptions about data into losses.)

## From scores to probabilities

A network doesn't produce probabilities. It produces arbitrary numbers z, of
any size and either sign, called the **logits**, and **softmax** turns them
into probabilities:

    p_i = e^(z_i) / Σ_j e^(z_j)

The exponential does half the job: e^z is positive for every z, and grows with
z, so a larger logit always gets a larger probability. Dividing by the sum does
the other half and makes the probabilities add up to 1. One property is worth
keeping in your pocket. Adding the same number c to every logit multiplies the
top and the bottom of the fraction by e^c, which cancels, so only the
differences between logits matter (chapter 18 uses this to keep the
exponentials from overflowing). Softmax comes back in chapter 19, where it
turns attention scores into weights, and in chapter 22, where sampling divides
the logits by a temperature first.

With softmax in place, the loss for the right token y is
−log p_y = −z_y + log Σ_j e^(z_j), because the logarithm of a fraction is the
difference of the logarithms and log e^(z_y) = z_y. Take the derivative with
respect to each z_i. The first term gives −1 if i = y and 0 otherwise. For the second, the derivative of log u is
1/u times the derivative of u, and in the sum only e^(z_i) depends on z_i, with
derivative e^(z_i). So it gives e^(z_i) / Σ_j e^(z_j), which is p_i again:

    ∂loss/∂z = p − onehot(y)

Here onehot(y) is the vector with a 1 at position y and 0 everywhere else. Read
the result aloud and it sounds almost too plain to be true: *what you
predicted, minus what happened*. If the model said 0.7 for the right token, its
logit is pushed up by 0.3, and every other logit is pushed down by whatever
probability it had been given. And nothing saturates the way it did in
chapter 2. A confidently wrong answer gets a gradient near 1, where a sigmoid
behind a squared error would have given it one near 0, and that is why language
models use the cross-entropy and not the squared error.

## The gradient of an average you can only sample

One more tool. Chapter 25 needs it, but it is easier to meet here, in calm
water, than in the middle of reinforcement learning. Suppose tokens are drawn
from the model's own p, each earns a reward r_i, and we want to raise the
average reward Σ p_i r_i, the expectation E[r]. The rewards don't depend on the
model's parameters, so its gradient is Σ r_i ∇p_i, where ∇ is the gradient with
respect to the parameters (chapter 2). With a huge vocabulary we can't compute
the sum, only draw samples. (In chapter 25 an outcome is a whole generated
text, and the possible texts are far too many to list.) But the derivative of a
logarithm is ∇log p_i = ∇p_i / p_i, so ∇p_i = p_i ∇log p_i, and

    ∇ Σ p_i r_i = Σ p_i · r_i ∇log p_i = average of r · ∇log p over samples

The middle sum is an expectation over p, so samples drawn from p estimate it,
the way a text estimates the cross-entropy. The recipe, then: draw tokens,
multiply each one's ∇log p by its reward, and average. This **log-derivative
trick** turns a wish ("make good outcomes likely") into something a tape can
compute, because −log p is the cross-entropy of the drawn token, and the tape
already computes that gradient.

There is a free lunch hiding in it, too, which is rare enough in this field to
deserve a proof. You may subtract any constant b from every reward without
changing the average. What b adds is

    −b · Σ p_i ∇log p_i  =  −b · Σ ∇p_i  =  −b · ∇(Σ p_i)  =  −b · ∇1  =  0

since the probabilities always add up to 1, whatever the parameters; in the
notation of expectations, E[∇log p] = 0. Such a constant is called a
**baseline**. It can't change what the samples average to, but a well-chosen
one makes that average much less noisy, and chapter 25 measures by how much
when it builds the policy gradient on this.

## Build it: the smallest language model

Time to build one. A **bigram** model predicts each character from the one
before it, and there are two ways to make one: count, or learn. We'll do both,
on the same text, and compare. Save as `python/mine/counts.py`:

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

Read the first lines as a price list. Knowing nothing costs ln 13 = 2.56 nats
per character; knowing how common each letter is saves a little; knowing the
previous character saves a lot.

The counted table is the maximum-likelihood answer: no table of bigram
probabilities does better on this text. Why? Group the loss by the previous
character. Each group is a cross-entropy, between the counted frequencies of
what came next and that character's row of the table, and since KL ≥ 0 it is
smallest when the row equals the frequencies. Gradient descent was told nothing
about counting, and it walks to the same number anyway. It approaches it without
ever arriving, because a pair that never occurs should get probability 0, and
softmax would need a logit of −∞ for that. And at step 0, the gradient on the
tape is exactly "what you predicted, minus what happened" (a difference of
0.0e+00, which is as exact as floating point gets).

Don't let its size fool you: the second half of the program *is* a language
model, trained the way the big ones are. Everything that follows replaces its
one table, `embed(W, x)`, with a function that can look further back than one
character. (Tables have a way of coming back, though; chapter 24 puts one
inside a large model.)

Nor should you be too impressed by 0.94 nats. I measured it on the very text I
counted, which is a little like grading an exam with the answer sheet in hand;
on new text, a single pair the table never saw would cost infinite surprise.
Chapter 21 comes back to this.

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
