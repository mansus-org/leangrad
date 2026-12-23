# 1. Models, data and loss

A **model** is a function with adjustable numbers inside it. Those numbers are
its **parameters** (or *weights*). The perceptron of `Examples/Perceptron.lean`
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
