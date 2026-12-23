# 1. Models, data and loss

A **model** is a function with adjustable numbers inside it. Those numbers are
its **parameters** (or *weights*). The perceptron we will build
(in Lean, [`Examples/Perceptron.lean`](../Examples/Perceptron.lean); in Python,
[`python/examples/perceptron.py`](../python/examples/perceptron.py))
is about the smallest useful one:

    prediction = σ(x · w + b)

- `x` is one example's **features**: a list of n numbers describing it.
- `w` (n numbers) and `b` (one number) are the parameters.
- `x · w = x₁w₁ + x₂w₂ + … + xₙwₙ` is the **dot product**: a weighted sum,
  where each weight says how much its feature matters.
- `σ(z) = 1 / (1 + e^(−z))` is the **sigmoid**, which squashes any number into
  (0, 1), so the prediction reads like a probability.

<!-- figure: neuron | The perceptron. Each feature is multiplied by its weight, the products are added up together with b, and the sigmoid squashes the sum into a prediction between 0 and 1. -->

**Data** is a pile of examples with known answers: inputs `x` and targets `y`.
Stacking B examples as rows gives a matrix X with B rows and n columns, and the
predictions for all of them at once are `σ(X·w + b)`, one per row.

A **loss** is one number that says how wrong the model is on the data. The
perceptron uses the mean squared error:

    L(w, b) = mean over examples of (prediction − target)²

It is 0 when every prediction is exact and grows with every mistake.
**Training** (or **learning**) means changing w and b to make L small. That is
the whole idea. Everything in machine learning is a variation on "pick a model,
pick a loss, make the loss small", including language models, which only differ
in the function (much bigger) and the loss (chapter 17).

The example generates its data from a hidden "teacher" perceptron with known
weights, so we know a perfect answer exists, and can check that training finds
it.

## Why squares?

The loss is a choice, and the choice says which mistakes you mind. Squaring
makes every mistake count, whatever its sign, and big ones count more than in
proportion: one error of 0.4 costs as much as four of 0.2. The square is also
smooth, with slope 2 · (error), so the correction shrinks as the error does. The
absolute value has a kink at 0 and pushes just as hard for a tiny error as for a
large one.

There is a deeper reason. If the targets are the truth plus bell-shaped noise,
the parameters with the least squared error are also the ones that make the
observed data most likely. Chapter 17 derives losses this way, from an
assumption about the data. For answers that are *categories* (which word comes
next?) the same reasoning gives another loss, the cross-entropy, which is what
language models use.

## What one neuron can say, and what it can't

The equation x · w + b = 0 describes a flat boundary: a line in two dimensions,
a plane in three. On one side the neuron says more than ½, on the other less.
The weights give the direction of the boundary, b moves it, and the length of w
decides how sharply the answer changes across it. That is all a neuron can
express.

Some simple questions have no flat boundary. The classic one is "are the two
inputs different?" (XOR). The answer is yes at (0, 1) and (1, 0), no at (0, 0)
and (1, 1), and no line puts the first two on one side and the others on the
other.

The way out is to feed neurons to neurons. Let one compute roughly "x₁ or x₂",
another "x₁ and x₂", and a third "the first but not the second". The middle
layer turns the inputs into *new features* for which a flat boundary is enough.
That is what a deep network does: every layer rewrites the features until the
last question is easy. With enough neurons in one middle layer, a network can
approximate any continuous function on a bounded region. That theorem promises
that good weights exist. It doesn't say how many neurons you need, or that
training will find the weights.

The sigmoid is essential here. Without a curved function between them, two
layers are A·(B·x) = (A·B)·x, which is a single layer again.

## Build it: a neuron in twenty lines

You will write your own small engine in Part I, one file per chapter, before
touching LeanGrad's. Make a folder `python/mine/` (git ignores it) and save
this as `python/mine/neuron.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (64, 3))          # 64 examples, 3 inputs each
w_true, b_true = np.array([1.5, -2.0, 0.5]), 0.5

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(w, b):
    return sigmoid(X @ w + b)

y = predict(w_true, b_true)              # the answers the teacher gives

def loss(w, b):
    d = predict(w, b) - y
    return np.sum(d * d) / len(y)

w, b = np.zeros(3), 0.0
if __name__ == "__main__":
    print(f"untrained: {loss(w, b):.6f}   teacher: {loss(w_true, b_true):.6f}")
```

Read it against the formulas above:

- `X @ w` is numpy's matrix-vector product: 64 dot products at once, one per
  example. `+ b` adds the same number to each, and `sigmoid` works entry by
  entry, so `predict` returns 64 predictions.
- `loss` squares each difference and averages them.
- `y` comes from the teacher's weights, so we know the best possible loss: 0.

From the `python/` folder, inside `nix-shell`:

```
$ uv run mine/neuron.py
untrained: 0.091368   teacher: 0.000000
```

With all weights at zero, every prediction is σ(0) = 0.5, whatever the
input. The rest of Part I is about getting from the first number to the second
without peeking at `w_true`.

## The examples you haven't seen

A low loss on the data isn't the goal. The goal is good answers on *new*
examples. The two can come apart, because a flexible enough model can memorize.
Here we fit polynomials, whose number of parameters we can choose, to 12 noisy
points of a sine curve. Save as `python/mine/fit.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
truth = lambda x: np.sin(3 * x)
x, x_new = rng.uniform(-1, 1, 12), rng.uniform(-1, 1, 1000)
y = truth(x) + rng.normal(0, 0.2, 12)                # 12 noisy examples to learn from
y_new = truth(x_new) + rng.normal(0, 0.2, 1000)      # and 1,000 the model never sees

print("parameters   loss on its data   loss on new data")
for degree in (0, 1, 3, 5, 8, 11):
    p = np.polynomial.Polynomial.fit(x, y, degree)   # the best polynomial of this degree
    print(f"{degree + 1:10d}   {np.mean((p(x) - y)**2):16.4f}   {np.mean((p(x_new) - y_new)**2):16.4f}")
```

```
$ uv run mine/fit.py
parameters   loss on its data   loss on new data
         1             0.3891             0.6333
         2             0.1817             0.3138
         4             0.0238             0.0704
         6             0.0089             0.1561
         9             0.0057             0.2172
        12             0.0000           112.1703
```

The first column of losses always falls: more parameters fit the data better,
and 12 of them fit 12 points exactly. The second falls and then rises:

- With 1 or 2 parameters the model is too simple for the curve. This is
  **underfitting**, and both losses are high.
- With 12 it passes through every point, noise included, and swings wildly in
  between. This is **overfitting**: a perfect score on its own data and nonsense
  on new data.

The noise has a variance of 0.2² = 0.04, and no model can do better than that on
new data. A training loss well below it means that the model has begun to fit the noise.

So we always keep some data aside and measure on it. The data you train on is
the **training set**. The data you use to make choices (how many parameters,
when to stop) is the **validation set**. The data you touch once, at the end, is
the **test set**. More data also helps: with 10,000 points, 12 parameters
couldn't bend around the noise.

Counting parameters isn't the whole story. Neural networks often have more
parameters than examples, *can* memorize even random answers (Zhang et al.,
2016), and still do well on new data when the answers make sense. Why training
prefers the good solutions among so many is not fully understood. The rule for
practice doesn't depend on it: measure on data the model hasn't seen.

## Warm-ups

P for pen and paper, I for the Python interpreter (`uv run python` in the
`python/` folder). Each takes a few minutes, and every chapter's have
[answers](answers.md#chapter-1).

- **P1.** A neuron has w = (2, −1) and b = 0.5. Compute z and σ(z) for
  x = (1, 2). Keep x₁ = 1: for which x₂ is the answer exactly ½?
- **P2.** Three predictions are 0.5, 1 and 0. All three targets are 1. What is
  the mean squared error? If you could correct one prediction, which one, and
  what would the loss become?
- **P3.** Show that σ(−z) = 1 − σ(z).
- **I1.** Mathematically, σ(z) never reaches 1. In Python, find the smallest whole
  z for which `1 / (1 + math.exp(-z)) == 1` is `True`. Guess first.

## Exercises

1. Set `w` by hand to something you think is closer to the teacher, and see
   whether the loss agrees. How long would this take with 1,000 weights?
2. Replace the squared error by the mean of `abs(d)`. Is the teacher still the
   best model? Which of the two punishes one big mistake more than several small
   ones?
3. Add noise to `y`: `y + rng.normal(0, 0.1, 64)`. What is the teacher's loss
   now, and can any model reach 0?

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, chapter 5, "Machine Learning Basics". <https://www.deeplearningbook.org/contents/ml.html>
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning*, the chapter "Linear Regression", with code. <https://d2l.ai/chapter_linear-regression/index.html>
- Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 1958. The original perceptron. <https://doi.org/10.1037/h0042519>
- Zhang et al., "Understanding deep learning requires rethinking generalization", ICLR 2017. Networks that memorize random labels. <https://arxiv.org/abs/1611.03530>
