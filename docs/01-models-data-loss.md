# 1. Models, data and loss

A **model** is a function with knobs on it. The knobs are numbers, called the
model's **parameters** (or *weights*), and turning one of them changes the
output the function gives for the same input. The perceptron I build first
(in Lean, [`Examples/Perceptron.lean`](../Examples/Perceptron.lean); in Python,
[`python/examples/perceptron.py`](../python/examples/perceptron.py))
is about the smallest useful model, and the whole of it fits on one line:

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

L is 0 when every prediction is exact, and every mistake adds to it.
**Training** (or **learning**) means changing w and b until L is small.
Everything in machine learning, language models included, is some variation on
this recipe: pick a model, pick a loss, make the loss small. For a language
model, only the function (much bigger) and the loss (chapter 17) are different.

The perceptron example makes up its own data: a hidden "teacher" perceptron,
with weights I chose, produces the targets, which is all a benchmark needs. The
neuron you build in this chapter learns something real instead, a part of
every computer's adder.

## Squaring the error

The loss is a choice, and the square says which mistakes you mind most. It
counts every mistake whatever its sign, and it counts big ones more than in
proportion: one error of 0.4 costs as much as four errors of 0.2
(0.4² = 0.16 = 4 · 0.2²). The square is also smooth, and its slope,
2 · (error), grows in proportion to the error, the way a spring pulls back in
proportion to how far you stretch it. A big error gets a strong pull back
towards the target, and a small one a gentle pull. The absolute value has a
kink at 0 and pulls as hard on a tiny error as on a large one.

Both rules in numbers. The first part prices an error under each rule and
measures its pull by nudging, the way chapter 2 measures a slope. The second
asks which single answer is best for five numbers, 1, 2, 3, 4 and 100, one of
which is wild. Save it as `python/mine/squares.py`:

```python
import numpy as np

costs = {"squared": np.square, "absolute": np.abs}
pull = lambda cost, e, h=1e-6: (cost(e + h) - cost(e - h)) / (2 * h)

if __name__ == "__main__":
    print("error   squared: cost  pull   absolute: cost  pull")
    for e in (0.01, 0.2, 0.4, 3.0):
        s, a = costs.values()
        print(f"{e:5.2f}   {s(e):15.4f}  {pull(s, e):4.2f}   {a(e):15.2f}  {pull(a, e):4.2f}")

    data = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    guesses = np.linspace(0, 110, 11001)
    for name, cost in costs.items():
        best = guesses[np.argmin([cost(data - g).mean() for g in guesses])]
        print(f"best single answer, {name} error: {best:.2f}")
```

```
$ uv run mine/squares.py
error   squared: cost  pull   absolute: cost  pull
 0.01            0.0001  0.02              0.01  1.00
 0.20            0.0400  0.40              0.20  1.00
 0.40            0.1600  0.80              0.40  1.00
 3.00            9.0000  6.00              3.00  1.00
best single answer, squared error: 22.00
best single answer, absolute error: 3.00
```

<!-- figure: c01-squares | The two costs of an error, squared and absolute, with the pull (the slope) of each marked at an error of 0.4. The square's pull grows with the error; the absolute value pulls the same everywhere except at 0, where it has a kink. -->

The squared pull is twice the error: 3.00 is pulled 300 times harder than 0.01,
where the absolute error pulls with 1.00 whichever it is. The wild 100 drags
the best answer under the squared error to 22.00 (the mean of the five), and
leaves the absolute error at 3.00 (their median), because to it 100 is one
mistake whatever its size.

The square can also be derived from an assumption about the data, the way
chapter 17 derives losses. If the targets are the truth plus bell-shaped noise,
the parameters with the least squared error are also the ones that make the
observed data most likely. For answers that are *categories* (which word comes
next?), the same reasoning produces a different loss, the cross-entropy, which
is the one language models are trained on.

## Boundaries and layers

The perceptron is a single **neuron**: one weighted sum, then a curved
function. The equation x · w + b = 0 describes a flat boundary: a line in two
dimensions, a plane in three, and, in the sixteen dimensions of the perceptron
example, something nobody can picture. Since σ(0) = ½, the neuron's prediction
is more than ½ on one side of the boundary and less on the other. The weights
set the direction of the boundary, b slides it, and the length of w decides how
sharply the prediction flips as you cross it.

A question whose yes and no can't be separated by one flat boundary is out of a
single neuron's reach, and some very simple questions are like that. Take "are
the two inputs different?", known as XOR. The answer is yes at (0, 1) and
(1, 0) and no at (0, 0) and (1, 1), and no line puts the first two on one side
and the other two on the other. (Try it on paper; giving up takes about a
minute.)

The way out is to feed neurons to neurons. Let one neuron compute roughly "x₁
or x₂", another "x₁ and x₂", and a third, which reads those two, "the first but
not the second". The middle layer has turned the inputs into *new features*,
and for those features a flat boundary is enough. A deep network does this at
every layer: each layer rewrites the features it receives, until the question
left for the last layer is a simple one. With enough neurons in a single middle
layer, a network can approximate any continuous function on a bounded region
(the *universal approximation theorem*). The theorem promises that good weights
exist, and says nothing about how many neurons you need or whether training
will ever find them.

Stacking is worth doing only because of the sigmoid between the layers. Without
a curved function there, two layers with the weight matrices B and then A
compute A·(B·x), which is (A·B)·x: a single layer again, with the weights A·B.

XOR needs a middle layer, and three neurons are enough. Here they are with
weights I chose, no training: the sigmoid of 20 times a sum is nearly a step,
so each neuron says "yes" or "no". Save it as `python/mine/layers.py`:

```python
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
xor = np.array([0, 1, 1, 0])

def hidden(X):
    either = sigmoid(20 * X[:, 0] + 20 * X[:, 1] - 10)    # roughly: x1 or x2
    both = sigmoid(20 * X[:, 0] + 20 * X[:, 1] - 30)      # roughly: x1 and x2
    return np.stack([either, both], axis=1)

def answer(X):
    h = hidden(X)
    return sigmoid(20 * h[:, 0] - 20 * h[:, 1] - 10)      # the first but not the second

if __name__ == "__main__":
    print(" x1  x2  either  both  answer")
    for x, h, a in zip(X, hidden(X), answer(X)):
        print(f"{x[0]:3.0f} {x[1]:3.0f}  {h[0]:6.2f} {h[1]:5.2f}  {a:6.2f}")

    rng = np.random.default_rng(0)
    A, B, v = rng.normal(size=(2, 2)), rng.normal(size=(2, 2)), rng.normal(size=2)
    print("two layers without a sigmoid are one layer:", np.allclose(A @ (B @ v), (A @ B) @ v))
```

```
$ uv run mine/layers.py
 x1  x2  either  both  answer
  0   0    0.00  0.00    0.00
  0   1    1.00  0.00    1.00
  1   0    1.00  0.00    1.00
  1   1    1.00  1.00    0.00
two layers without a sigmoid are one layer: True
```

<!-- figure: c01-xor | Left: the four XOR inputs in the plane, where no line has the two 1s (solid) on one side and the two 0s (hollow) on the other. Right: the same four points in the hidden neurons' features, where one line does. -->

The two hidden neurons turn the four inputs into new features, "either" and
"both", and in those the answer is a flat boundary: the output neuron says yes
to "either" and no to "both", and the table comes out 0, 1, 1, 0. The last line
is the collapse from the paragraph above, checked on random matrices: without
the sigmoids the two layers are one.

## Build it: a neuron in twenty lines

Through Part I you write a small engine of your own, one file per chapter,
before you touch LeanGrad's. Its first job is the carry of a one-bit adder. A
computer adds two binary numbers one column at a time, as you would on paper:
each column adds two bits, a and b, and the carry c from the column to its
right, and passes a carry of 1 to the next column when at least two of the
three are 1 (1 + 1 + 0 is 10 in binary). Its truth table has eight rows, and
that is all the data there is. Make a folder `python/mine/` (git ignores it)
and save this as `python/mine/neuron.py`:

```python
import numpy as np

# The carry of a one-bit adder: adding the bits a and b and an incoming carry c
# carries 1 on when at least two of the three are 1. All eight cases, one per row.
X = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)
y = (X.sum(axis=1) >= 2).astype(float)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(w, b):
    return sigmoid(X @ w + b)

def loss(w, b):
    d = predict(w, b) - y
    return np.sum(d * d) / len(y)

w, b = np.zeros(3), 0.0
w_rule, b_rule = np.array([10.0, 10.0, 10.0]), -15.0   # "a + b + c > 1.5", written by hand
if __name__ == "__main__":
    print(f"untrained: {loss(w, b):.6f}   a rule written by hand: {loss(w_rule, b_rule):.6f}")
```

Read it against the formulas above:

- `X` holds the eight combinations of a, b and c, one per row, and `y` the
  carry of each: 1 where the row adds up to 2 or more.
- `X @ w` is numpy's matrix-vector product: 8 dot products at once, one per
  example. `+ b` adds the same number to each, and `sigmoid` works entry by
  entry, so `predict` returns 8 predictions.
- `loss` squares each difference and averages them.
- `w_rule` and `b_rule` are a rule I wrote by hand: carry when a + b + c is
  more than 1.5, with weights large enough to push the sigmoid close to 0 or 1.

From the `python/` folder, inside `nix-shell`:

```
$ uv run mine/neuron.py
untrained: 0.250000   a rule written by hand: 0.000034
```

With all weights at zero, every prediction is σ(0) = 0.5 whatever the input,
so every target, 0 or 1, is 0.5 away, and the loss is 0.5² = 0.25. The rule
comes close to 0 without reaching it: σ never quite gets to 0 or 1 (warm-up
I1), so no finite weights give a loss of exactly 0, and larger ones only come
closer. The rest of Part I is about getting from 0.25 to something as good as
the rule, without writing the rule by hand.

## The examples you haven't seen

What you want from a model is good predictions on *new* examples. A low loss on
the data it was trained on doesn't guarantee them, because a model that is
flexible enough can memorize that data. To watch it happen, we fit polynomials
to real measurements: the carbon dioxide in the air, measured every month at
Mauna Loa in Hawaii since 1958, the record known as the Keeling curve. From
2019 to 2024 it rises steadily, from 409 to 427 parts per million (ppm), and
swings up and down by about 3.5 ppm with the seasons, as plants in the northern
hemisphere grow and die back. The program picks 12 of those 72 months at random
to learn from and keeps the other 60 aside. Polynomials suit the experiment
because we can choose how many parameters they get: one of degree d has d + 1
coefficients. Save as `python/mine/fit.py` (it downloads 60 KB from NOAA the
first time):

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt"
data = Path(__file__).with_name("co2_mm_mlo.txt")
if not data.exists():
    urlretrieve(URL, data)
rows = np.loadtxt(data, comments="#")                   # year, month, date, CO2 in ppm, ...
recent = rows[(rows[:, 0] >= 2019) & (rows[:, 0] < 2025)]
t, co2 = recent[:, 2], recent[:, 3]
x = (t - t.mean()) / (t.max() - t.mean())               # time, scaled to -1 ... 1
rng = np.random.default_rng(0)
seen = rng.permutation(len(x))[:12]                     # 12 months to learn from
new = np.setdiff1d(np.arange(len(x)), seen)             # and 60 the model never sees

print(f"{len(x)} months, {co2.min():.1f} to {co2.max():.1f} ppm")
print("parameters   loss on its data   loss on new data")
for degree in (0, 1, 3, 5, 8, 11):
    p = np.polynomial.Polynomial.fit(x[seen], co2[seen], degree)   # the best polynomial of this degree
    print(f"{degree + 1:10d}   {np.mean((p(x[seen]) - co2[seen])**2):16.4f}   {np.mean((p(x[new]) - co2[new])**2):16.4f}")
```

```
$ uv run mine/fit.py
72 months, 408.7 to 426.9 ppm
parameters   loss on its data   loss on new data
         1            16.9207            23.8365
         2             6.0832             6.2333
         4             5.7538             6.0824
         6             5.3330             6.4907
         9             0.7154          1253.0192
        12             0.0000       3201763.7832
```

The losses are mean squared errors, in ppm². Read the last row first. With 12
parameters the polynomial passes through all 12 months exactly, so its loss on
them is 0.0000; on the other 60 the same polynomial scores 3,201,764. To hit
every point it swings wildly in between them and beyond them, and a mean
squared error of 3.2 million means misses of around 1,800 ppm (√3,201,764 ≈
1,789), on a curve that stays between 409 and 427. That is **overfitting**: a
perfect score on its own data, and nonsense on new data. With 9 parameters it is
milder and still bad: misses of about 35 ppm.

Going down the table, the loss on the model's own data only ever falls, because
more parameters fit the data better, while the loss on new data falls and then
climbs again. At the top, with 1 parameter (the average), the model is too
simple even for the rising trend, and both losses are high: that is
**underfitting**. The best score on new data, 6.08, belongs to the
4-parameter cubic, with the straight line close behind at 6.23.

Real data puts a floor under the loss on new data, and here we can see where it
comes from. A smooth curve through 12 scattered months can follow the trend but
not the seasons, so the seasonal swing is noise as far as these models are
concerned. NOAA also publishes the series with the seasonal cycle removed, and
over these six years the seasonal part alone has a **variance** (a mean square)
of 4.7 ppm², while a straight line through the adjusted series leaves only
0.26. So about 5 ppm² is the best such a model can do on new data, and 6.08 is
close to it. A loss on its own data well below that floor, like the 9-parameter
model's 0.72, means that the model has started to learn its 12 months by heart.

The defence is to keep some data aside and measure on it. You train on the
**training set**, make your choices (how many parameters, when to stop) by
measuring on the **validation set**, and keep the **test set** for one
measurement at the very end. The test set only works if that really is the one
time you touch it. More data helps as well: the more points a curve must pass
near, the less room it has to swing between them (exercise 4).

Counting parameters isn't the whole story, though. Neural networks often have
more parameters than examples, and they *can* memorize even random answers
(Zhang et al., 2016), yet when the answers make sense they do well on new data.
Why training prefers the good solutions among so many is not fully understood,
and I find it one of the stranger facts in this book. Whatever the explanation
turns out to be, the way to find out whether a network is memorizing its data
is to measure its loss on data it hasn't seen.

## Fill in the code

The neuron of this chapter, in your hands: complete `predict` and `loss`, the
two functions of `mine/neuron.py`, then check them. Untrained (every weight
0), the neuron answers 0.5 everywhere, so its loss is 0.25; the rule written
by hand scores about 0.000034.

```python exercise=mse file=mine/ex_mse.py
import numpy as np

# The carry of a one-bit adder, as in mine/neuron.py: all eight cases, one per row.
X = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)
y = (X.sum(axis=1) >= 2).astype(float)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(w, b):
    """The neuron's answer for each row of X, between 0 and 1."""
    return ___

def loss(w, b):
    """The mean of the squared differences between the answers and y."""
    d = ___
    return ___

if __name__ == "__main__":
    print(f"untrained: {loss(np.zeros(3), 0.0):.6f}")
    print(f"the rule:  {loss(np.array([10.0, 10.0, 10.0]), -15.0):.6f}")
```

```python check=mse
import numpy as np
from ex_mse import X, y, loss, predict

def test_one_answer_per_row_between_0_and_1():
    p = predict(np.array([1.0, -2.0, 0.5]), 0.3)
    assert p.shape == (8,) and np.all((0 < p) & (p < 1))

def test_untrained_it_answers_one_half():
    assert np.allclose(predict(np.zeros(3), 0.0), 0.5)

def test_untrained_its_loss_is_a_quarter():
    assert abs(loss(np.zeros(3), 0.0) - 0.25) < 1e-12

def test_the_loss_is_a_mean_not_a_sum():
    w, b = np.array([0.3, -0.1, 0.2]), -0.4
    d = 1 / (1 + np.exp(-(X @ w + b))) - y
    assert abs(loss(w, b) - np.mean(d * d)) < 1e-12

def test_the_rule_written_by_hand_is_nearly_right():
    assert 3.3e-5 < loss(np.array([10.0, 10.0, 10.0]), -15.0) < 3.5e-5
```

```python solution=mse
import numpy as np

# The carry of a one-bit adder, as in mine/neuron.py: all eight cases, one per row.
X = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)
y = (X.sum(axis=1) >= 2).astype(float)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(w, b):
    """The neuron's answer for each row of X, between 0 and 1."""
    return sigmoid(X @ w + b)

def loss(w, b):
    """The mean of the squared differences between the answers and y."""
    d = predict(w, b) - y
    return np.sum(d * d) / len(y)

if __name__ == "__main__":
    print(f"untrained: {loss(np.zeros(3), 0.0):.6f}")
    print(f"the rule:  {loss(np.array([10.0, 10.0, 10.0]), -15.0):.6f}")
```

## Warm-ups

P for pen and paper, I for the Python interpreter (`uv run python` in the
`python/` folder). Each takes a few minutes, and the warm-ups of every chapter
have [answers](answers.md#chapter-1).

- **P1.** A neuron has w = (2, −1) and b = 0.5. Compute z and σ(z) for
  x = (1, 2). Keep x₁ = 1: for which x₂ is the prediction exactly ½?
- **P2.** Three predictions are 0.5, 1 and 0. All three targets are 1. What is
  the mean squared error? If you could correct one prediction, which one, and
  what would the loss become?
- **P3.** Show that σ(−z) = 1 − σ(z).
- **I1.** Mathematically, σ(z) never reaches 1. In Python, find the smallest whole
  z for which `1 / (1 + math.exp(-z)) == 1` is `True`. Guess first.

## Exercises

1. Set `w` and `b` by hand to other rules: a + b + c > 2.5 (the AND of the
   three bits) or a + b + c > 0.5 (their OR). What does the loss say about
   each as a carry? How long would guessing take with 1,000 weights?
2. Replace the squared error by the mean of `abs(d)`. Does the rule still beat
   the untrained neuron, and by how much? Which of the two losses punishes one
   big mistake more than several small ones?
3. Change the first row of `y` to 1, as if the truth table had a misprint. Can
   any weights now bring the loss near 0? (Try to draw the boundary.)
4. In `fit.py`, learn from 36 months instead of 12. Which number of parameters
   is best now, and what happened to the 12-parameter row?

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, chapter 5, "Machine Learning Basics". <https://www.deeplearningbook.org/contents/ml.html>
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning*, the chapter "Linear Regression", with code. <https://d2l.ai/chapter_linear-regression/index.html>
- NOAA Global Monitoring Laboratory, "Trends in CO2": the Mauna Loa record and how it is measured. <https://gml.noaa.gov/ccgg/trends/>
- Rosenblatt, "The perceptron: a probabilistic model for information storage and organization in the brain", *Psychological Review* 65(6), 1958. The original perceptron. <https://doi.org/10.1037/h0042519>
- Zhang et al., "Understanding deep learning requires rethinking generalization", ICLR 2017. Networks that memorize random labels. <https://arxiv.org/abs/1611.03530>
