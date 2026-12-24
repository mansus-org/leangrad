# 1. Models, data and loss

A **model** is a function with knobs on it. The knobs are numbers (its
**parameters**, or *weights*, depending on who is talking), and everything this
book calls learning comes down to turning them until the function is less
wrong. The perceptron I build first
(in Lean, [`Examples/Perceptron.lean`](../Examples/Perceptron.lean); in Python,
[`python/examples/perceptron.py`](../python/examples/perceptron.py))
is about the smallest model that is still good for anything, which makes it a
fine place to start:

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

It is 0 when every prediction is exact, and every mistake makes it grow.
**Training** (or **learning**) means changing w and b until L is small, and I'm
sorry to report that there is no deeper secret: everything in machine learning,
language models included, is some variation on "pick a model, pick a loss, make
the loss small". Language models only pick a much bigger function and a
different loss (chapter 17).

My example cheats a little, on purpose. It generates its data from a hidden
"teacher" perceptron whose weights I chose, so a perfect answer is known to
exist, and we can check whether training finds it.

## Why squares?

The loss is a choice, and the choice says which mistakes you mind. Squaring
counts every mistake whatever its sign, and it counts big ones more than in
proportion: one error of 0.4 costs as much as four errors of 0.2. The square is
also smooth, with slope 2 · (error), so it behaves like a spring: the further
it is stretched, the harder it pulls, and near the answer it pulls gently. The
absolute
value has a kink at 0 and pushes as hard on a tiny error as on a large one.

There is also a deeper reason, which chapter 17 works out properly. If the
targets are the truth plus bell-shaped noise, the parameters with the least
squared error are also the ones that make the observed data most likely: the
loss follows from an assumption about the data. For answers that are
*categories* (which word comes next?), the same reasoning produces a different
loss, the cross-entropy, and that is the one language models are trained on.

## What one neuron can say, and what it can't

The equation x · w + b = 0 describes a flat boundary: a line in two dimensions,
a plane in three, and in the sixteen dimensions of the perceptron example,
something nobody can picture. On one side the neuron says more than ½, on the other side
less. The weights set the direction of the boundary, b slides it, and the
length of w decides how sharply the answer flips as you cross it. A neuron can
express that, and nothing else.

That isn't much, and some very simple questions are out of its reach. The
classic one is "are the two inputs different?", known as XOR. The answer is yes
at (0, 1) and (1, 0) and no at (0, 0) and (1, 1), and no line puts the first
two on one side and the other two on the other. (Try it on paper; giving up
takes about a minute.)

The way out is to feed neurons to neurons. Let one neuron compute roughly "x₁
or x₂", another "x₁ and x₂", and a third, which reads those two, "the first but
not the second". The middle layer has turned the inputs into *new features*,
and for those a flat boundary is enough. This is what a deep network does:
every layer rewrites the features, until the question left for the last layer
is a simple one. How far can that go? With enough neurons in one middle
layer, a network can approximate any continuous function on a bounded region
(the *universal approximation theorem*). The theorem promises that good weights
exist. It is silent on how many neurons you need, and on whether training will
ever find the weights.

The sigmoid is what makes the stacking worth doing. Without a curved function
between them, two layers with the weight matrices B and then A compute
A·(B·x), which is (A·B)·x: a single layer again, with the weights A·B.

## Build it: a neuron in twenty lines

Through Part I you write a small engine of your own, one file per chapter,
before you touch LeanGrad's. Make a folder `python/mine/` (git ignores it) and
save this as `python/mine/neuron.py`:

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

With all weights at zero, every prediction is σ(0) = 0.5 whatever the input,
which is the model's way of shrugging. The rest of Part I is about getting from
the first number to the second without peeking at `w_true`.

## The examples you haven't seen

A low loss on the data you have is pleasant, but what you want is good answers
on *new* examples, and a model that is flexible enough can give you the first
without the second, by memorizing. To watch that happen, we fit polynomials to
12 noisy points of a sine curve. Polynomials suit the experiment because we can
choose how many parameters they get: one of degree d has d + 1 coefficients.
Save as `python/mine/fit.py`:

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

The first column of losses only ever falls: more parameters fit the data
better, and 12 of them fit 12 points exactly. The second column falls and then
climbs again. With 1 or 2 parameters the model is too simple for the curve, and
both losses are high; that is **underfitting**. With 12 it passes through every
point, noise included, and swings wildly in between to manage it. That is
**overfitting**: a perfect score on its own data, and nonsense on new data (a
mean squared error of 112 means misses of around 10, on a problem whose true
curve stays between −1 and 1).

Where is the floor? The noise has a **variance** (a mean square) of
0.2² = 0.04, 0.2 being the spread we passed to `rng.normal`, and that is about
what the true curve itself scores on new data. No model can do better. A
training loss well below 0.04 means that the model has started to learn the
noise by heart.

The defence is to keep some data aside and measure on it. The data you train on
is the **training set**; the data you use to make choices (how many parameters,
when to stop) is the **validation set**; and the data you touch once, at the
very end, is the **test set**, which only works if you really do touch it once.
More data helps as well: with 10,000 points, 12 parameters couldn't bend around
the noise.

Counting parameters isn't the whole story, though. Neural networks often have
more parameters than examples, and they *can* memorize even random answers
(Zhang et al., 2016), yet when the answers make sense they do well on new data.
Why training prefers the good solutions among so many is not fully understood,
and I find it one of the stranger facts in this book. The rule for practice
doesn't wait for the theory: measure on data the model hasn't seen.

## Warm-ups

P for pen and paper, I for the Python interpreter (`uv run python` in the
`python/` folder). Each takes a few minutes, and the warm-ups of every chapter
have [answers](answers.md#chapter-1).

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
