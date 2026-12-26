# 2. Derivatives and gradient descent

Chapter 1 left the untrained neuron at a loss of 0.25, and a rule written by
hand at 0.000034.
Closing that gap means making L smaller without being able to see the shape of
the function. Someone coming down a hill in thick fog solves the same problem
by feeling which way the ground slopes underfoot, taking a small step downhill,
and feeling again.

The **derivative** of a function at a point is its slope there: how much the
output changes per unit change of the input, for very small changes. For
f(w) = w², the slope at w = 3 is 6: nudging w from 3 to 3.001 changes f by
about 0.006 (from 9 to 9.006001, if you want every digit).

With many parameters, each has a slope of its own. The **partial derivative**
∂L/∂wᵢ (read "the partial derivative of L with respect to wᵢ"; the curly ∂
says that everything else is held still) is how L changes when only wᵢ moves.
Together, the partial derivatives of all the parameters form the **gradient**,
written ∇L or ∂L/∂w. It has the same shape as the parameters, and it points in
the direction in which L *increases* fastest, which means that stepping against
it decreases L fastest:

    w ← w − lr · ∂L/∂w            (gradient descent)

`lr`, the **learning rate**, is the step size. With too small a step training
crawls, and with too large a one each step overshoots the valley and L goes up
instead of down (change `lr` in
[`Examples/Perceptron.lean`](../Examples/Perceptron.lean) or in
[`python/examples/perceptron.py`](../python/examples/perceptron.py) to 40 and watch the loss). The
right value depends on the loss (the next section works out how): the
perceptron uses lr = 4, and the language model of chapter 20 uses Adam
(chapter 21) with 3·10⁻³.

<!-- figure: descent | Gradient descent on L(w) = (w − 3)² + 1, starting from w = 0 with learning rate 0.3. Each step moves against the slope, so the steps shrink as the curve flattens near the minimum. The values are computed, not sketched. -->

Why does a step against the gradient lower L? Up close, any smooth function
looks like a straight line (that is what having a derivative means), so for a
small step δ, L(w + δ) ≈ L(w) + ∇L · δ. Choose δ = −lr·∇L and the change is
−lr·|∇L|², where |∇L|² is the sum of the squared partial derivatives: negative
for small lr, whichever way the gradient points. Repeat until the gradient is
(nearly) zero, and you have reached a minimum, or at least a flat point.

## Step size

The straight-line picture is only good near the point, and what limits the step
is **curvature**: how fast the slope itself changes. The figure's function lets
us work this out exactly. For L(w) = (w − 3)² + 1 the slope is 2(w − 3), so one
step gives

    w − 3  ←  (w − 3) − lr · 2(w − 3)  =  (1 − 2·lr) · (w − 3)

Every step multiplies the distance to the minimum by the same factor,
1 − 2·lr. After ten steps from w = 0:

| lr | factor per step | w after 10 steps |
|---|---|---|
| 0.1 | 0.8 | 2.678: getting there |
| 0.5 | 0 | 3.000: exact after one step |
| 0.9 | −0.8 | 2.678: jumps across the minimum each time, still converges |
| 1.1 | −1.2 | −15.58: each jump lands further away |

The table takes a few lines to reproduce, with the first steps of each path,
and one more row: lr = 1.0, which sits on the boundary that the next paragraph
names. Save it as `python/mine/stepsize.py`:

```python
import numpy as np

def descend(lr, steps=10):
    w, path = 0.0, [0.0]
    for _ in range(steps):
        w = w - lr * 2 * (w - 3)                 # the slope of (w - 3)**2 + 1
        path.append(w)
    return np.array(path)

if __name__ == "__main__":
    print("lr    factor per step   w after 1, 2, 3 and 10 steps")
    for lr in (0.1, 0.5, 0.9, 1.0, 1.1):
        p = descend(lr)
        print(f"{lr:3.1f}   {1 - 2 * lr:15.1f}   {p[1]:7.2f} {p[2]:7.2f} {p[3]:7.2f} {p[10]:8.2f}")
```

```
$ uv run mine/stepsize.py
lr    factor per step   w after 1, 2, 3 and 10 steps
0.1               0.8      0.60    1.08    1.46     2.68
0.5               0.0      3.00    3.00    3.00     3.00
0.9              -0.8      5.40    1.08    4.54     2.68
1.0              -1.0      6.00    0.00    6.00     0.00
1.1              -1.2      6.60   -1.32    8.18   -15.58
```

<!-- figure: c02-stepsize | The ten steps of the program, from w = 0 toward the minimum at w = 3. Left: learning rates below the edge, where the distance shrinks by a fixed factor each step (0.9 overshoots and comes back). Right: at 1.0 the path never closes in, and above it each jump is longer than the last. -->

The rows for 0.1, 0.5, 0.9 and 1.1 are the table's. At lr = 1.0 the factor is
−1: w jumps between 6 and 0 for ever, always 3 away from the minimum, so for
this parabola 1.0 is the edge, and anything above it moves away.

For a parabola with curvature c (its second derivative, the slope of the slope:
here 2), descent converges when lr < 2/c. A real loss has a different curvature
in every direction, and a single learning rate has to suit them all: the most
curved direction sets the largest lr that is stable, and the least curved one
then crawls along at that rate. The mismatch is called **ill-conditioning**,
and momentum (at the end of this chapter) and Adam (chapter 21) are designed to
soften it.

## Minima and saddle points

A parabola has one minimum, and downhill leads there. The loss of a neural
network, seen as a function of all its weights, is nothing like a parabola, and
its gradient is zero at more than one kind of point:

- a **minimum**, where every direction goes up. It may be *local*: lower points
  can exist elsewhere;
- a **maximum**, where every direction goes down;
- a **saddle point**, up in some directions and down in others, like the middle
  of a horse's saddle.

For a long time the worry was bad local minima, valleys that trap training far
above the best answer, and for large networks they turned out to be the smaller
problem. The intuition comes from counting directions: a flat point is a
minimum only if it curves up in *every* direction, and if each of a million
directions were a coin toss, that would happen about as often as a million
coins all landing heads. Dauphin et al. (2014) argue that most of the flat
points you meet at a high loss are saddles instead. Gradient descent slows down
near a saddle, but any small push toward a downhill direction grows.

Both claims in numbers. The first part runs gradient descent on x² − y², a
saddle (up along x, down along y), from a point a hair off the ridge, at y =
10⁻⁶. The second makes up flat points: the curvatures of a flat point in n
directions are the eigenvalues of a symmetric n × n matrix, and here the
matrices are random. It counts how often all n are positive. Save it as
`python/mine/saddle.py`:

```python
import numpy as np

def descend(start, lr=0.1, steps=100):
    p, path = np.array(start, dtype=float), []
    for _ in range(steps + 1):
        path.append(p.copy())
        p = p - lr * np.array([2 * p[0], -2 * p[1]])   # the gradient of x**2 - y**2
    return np.array(path)

def chance_all_up(n, rng, samples=100_000):
    A = rng.normal(size=(samples, n, n))
    return (np.linalg.eigvalsh(A + A.transpose(0, 2, 1)) > 0).all(axis=1).mean()

if __name__ == "__main__":
    path = descend([1.0, 1e-6])
    print("a saddle, x² − y²: up along x, down along y")
    for step in (0, 25, 50, 75, 100):
        x, y = path[step]
        print(f"step {step:3d}   x {x:9.2e}   y {y:9.2e}   height {x * x - y * y:10.2e}")

    rng = np.random.default_rng(0)
    print("\nrandom curvatures at a flat point: chance that all go up")
    for n in (1, 2, 3, 4):
        print(f"{n} directions: {chance_all_up(n, rng):6.1%}   (coin tosses: {0.5 ** n:6.1%})")
```

```
$ uv run mine/saddle.py
a saddle, x² − y²: up along x, down along y
step   0   x  1.00e+00   y  1.00e-06   height   1.00e+00
step  25   x  3.78e-03   y  9.54e-05   height   1.43e-05
step  50   x  1.43e-05   y  9.10e-03   height  -8.28e-05
step  75   x  5.39e-08   y  8.68e-01   height  -7.54e-01
step 100   x  2.04e-10   y  8.28e+01   height  -6.86e+03

random curvatures at a flat point: chance that all go up
1 directions:  49.8%   (coin tosses:  50.0%)
2 directions:  14.9%   (coin tosses:  25.0%)
3 directions:   2.5%   (coin tosses:  12.5%)
4 directions:   0.3%   (coin tosses:   6.2%)
```

<!-- figure: c02-saddle | Left: the distances |x| and |y| from the saddle on a log scale. |x| shrinks by 0.8 per step; |y| starts at 10⁻⁶ and grows by 1.2 per step, and the two cross at about step 35. Right: the chance that a random flat point is a minimum (solid) against n fair coins all landing heads (hollow). -->

Descent crawls while y is tiny, since the slope along y is 2y: after 25 steps y
is still 10⁻⁴. Then y grows 1.2 times per step and the point leaves the saddle
in a rush, with a height of −6.9·10³ at step 100. Random flat points are minima
less often than coin tosses would make them, and the chance falls fast with
every direction added (0.3% against 6.2% at four).

What training finds in practice is a point that is low enough, and not
necessarily *the* lowest one. Which point it finds depends on where it starts:
two training runs from different random weights end with different weights and
about the same loss.

## Build it: gradient descent by hand

For one neuron, the gradient can be worked out on paper. Write z = X·w + b, and
s = σ(z) for the predictions. Moving z changes the loss through s, and the
slope of the sigmoid is s(1 − s), so

    ∂L/∂z = 2/B · (s − y) · s · (1 − s)        one number per example
    ∂L/∂w = Xᵀ · ∂L/∂z                          each weight moves every z through its column of X
    ∂L/∂b = sum of ∂L/∂z                        b moves every z equally

Chapter 5 derives these steps properly. For now you don't have to trust them,
because a slope can always be measured by nudging, and the program below does
both. Save it as `python/mine/descend.py`:

```python
import numpy as np
from neuron import X, loss, predict, w, y, b

def gradient(w, b):
    s = predict(w, b)
    g = 2 / len(y) * (s - y) * s * (1 - s)   # dL/dz, one entry per example
    return X.T @ g, np.sum(g)                # dL/dw, dL/db

def nudged(w, b, h=1e-5):
    e = np.eye(3) * h
    gw = [(loss(w + e[k], b) - loss(w - e[k], b)) / (2 * h) for k in range(3)]
    return np.array(gw), (loss(w, b + h) - loss(w, b - h)) / (2 * h)

if __name__ == "__main__":
    print("formula:", *gradient(w, b)[0], gradient(w, b)[1])
    print("nudging:", *nudged(w, b)[0], nudged(w, b)[1])
    for step in range(1001):
        if step % 250 == 0:
            print(f"step {step:4d}  loss {loss(w, b):.2e}")
        gw, gb = gradient(w, b)
        w, b = w - 4.0 * gw, b - 4.0 * gb
    print("learned", w.round(3), round(b, 3))
    print("predictions", predict(w, b).round(3))
```

`gradient` is the three formulas above, written in numpy. `nudged` measures the
same slopes by moving one parameter at a time a little each way (chapter 6
calls this *central differences*). Training itself is the last two lines of
the loop.

```
$ uv run mine/descend.py
formula: -0.0625 -0.0625 -0.0625 0.0
nudging: -0.062499999997633886 -0.062499999997633886 -0.062499999997633886 0.0
step    0  loss 2.50e-01
step  250  loss 7.17e-03
step  500  loss 3.32e-03
step  750  loss 2.13e-03
step 1000  loss 1.56e-03
learned [6.095 6.095 6.095] -9.066
predictions [0.    0.049 0.049 0.958 0.049 0.958 0.958 1.   ]
```

The formula and the nudging agree to about eleven digits. Look at the numbers,
too. The three weights get the same slope, because the carry treats a, b and c
alike, and it is negative, so descent raises all three. b gets a slope of
exactly 0 at the start: the table has as many 1s as 0s, and with every
prediction at ½ the two pulls cancel.

In 1,000 steps the loss falls from 0.25 to 0.0016. The learned weights are
three equal numbers, and b is minus 1.49 times one of them, so the neuron
carries when 6.095·(a + b + c) − 9.066 > 0, that is, when a + b + c > 1.49:
training has found the rule from the eight examples alone. The predictions say
the same, close to 0 on the four rows with a carry of 0 and close to 1 on the
other four. The loss never reaches 0. As in chapter 1, only larger weights bring
the sigmoid closer to 0 and 1, so training keeps making them larger, more and
more slowly.

Nudging is too slow to train with. `nudged` needs two loss evaluations per
parameter: 8 here, and two million per step for a model with a million
parameters. `gradient` costs about as much as one or two evaluations, however
many parameters there are. Closing that gap for any model is the job of
chapters 4 and 5, which build a program that computes what `gradient` computes,
working from the code of the loss instead of from a formula on paper.

The claim at the top of the chapter was that a small step changes L by about
−lr·|∇L|². Here it is checked on chapter 1's neuron, for one step from the
untrained point at five learning rates. Save it as `python/mine/firstorder.py`:

```python
import numpy as np
import neuron as n
from descend import gradient

gw, gb = gradient(n.w, n.b)
g2 = gw @ gw + gb * gb

if __name__ == "__main__":
    print("lr      change of L    predicted by the slope   ratio")
    for lr in (0.01, 0.1, 1, 4, 40):
        change = n.loss(n.w - lr * gw, n.b - lr * gb) - n.loss(n.w, n.b)
        print(f"{lr:5g}   {change:12.6f}   {-lr * g2:20.6f}   {change / (-lr * g2):5.2f}")
```

```
$ uv run mine/firstorder.py
lr      change of L    predicted by the slope   ratio
 0.01      -0.000117              -0.000117    1.00
  0.1      -0.001165              -0.001172    0.99
    1      -0.010959              -0.011719    0.94
    4      -0.033917              -0.046875    0.72
   40       0.101531              -0.468750   -0.22
```

At 0.01 and 0.1 the change of L and the straight line's prediction agree to
within 1%. At 1 the line is 6% off, at 4 (the rate of the training above) 28%
too hopeful, and at 40 the step makes L worse, where the slope promised a big
gain: the line is a good picture only near the point.

## A gradient from a few examples

L is an average over all the examples, so its exact gradient needs every one of
them, and for a language model that would mean trillions of tokens for a single
step. Instead, take a random handful, a **mini-batch**, and use the gradient of
its loss. This is **stochastic gradient descent** (SGD); "stochastic" is a long
word for random.

It works because a random sample gets the average right on average: the
mini-batch gradient is the exact one plus noise with no preferred direction,
and the size of that noise falls as 1/√B, where B is the batch size.

Eight examples are too few to see this, so the next program uses a bigger real
data set with the same three inputs. Bhatt and Dhall (2009) sampled 245,057
pixels from photographs of faces of people of different ages, sexes and
origins, and labelled each as skin or not. A pixel's three numbers are its
blue, green and red, from 0 to 255, and the neuron has to say whether it is
skin. The program scales them to −0.5 … 0.5 and adds a fourth input that is
always 1, whose weight plays the part of b. Save as `python/mine/noise.py` (it
downloads 3.4 MB from the UCI Machine Learning Repository the first time):

```python
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/229/skin+segmentation.zip"
data = Path(__file__).with_name("skin.zip")
if not data.exists():
    urlretrieve(URL, data)
pixels = np.loadtxt(zipfile.ZipFile(data).open("Skin_NonSkin.txt"))   # blue, green, red, 1 = skin / 2 = not
X = np.column_stack([pixels[:, :3] / 255 - 0.5, np.ones(len(pixels))])   # the 1 plays the part of b
y = (pixels[:, 3] == 1).astype(float)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(0)

def gradient(w, rows):
    s = sigmoid(X[rows] @ w)
    return X[rows].T @ (2 / len(rows) * (s - y[rows]) * s * (1 - s))

def loss(w):
    return np.mean((sigmoid(X @ w) - y) ** 2)

print(f"{len(X)} pixels, {y.mean():.1%} of them skin")
w = np.zeros(4)
full = gradient(w, np.arange(len(X)))
print("examples   typical error of the gradient")
for B in (1, 16, 256, 4096):
    errors = [np.linalg.norm(gradient(w, rng.integers(0, len(X), B)) - full) for _ in range(500)]
    print(f"{B:8d}   {np.sqrt(np.mean(np.square(errors))) / np.linalg.norm(full):6.1%}")

for B, steps in ((len(X), 60), (64, 60), (64, 2000)):
    w = np.zeros(4)
    for _ in range(steps):
        w = w - 4.0 * gradient(w, rng.integers(0, len(X), B) if B < len(X) else np.arange(B))
    right = np.mean((sigmoid(X @ w) > 0.5) == y)
    print(f"batch {B:6d}, {steps:5d} steps: {B * steps:10,d} examples read, loss {loss(w):.4f}, right {right:.1%}")
```

```
$ uv run mine/noise.py
245057 pixels, 20.8% of them skin
examples   typical error of the gradient
       1   150.6%
      16    37.5%
     256     9.3%
    4096     2.4%
batch 245057,    60 steps: 14,703,420 examples read, loss 0.0978, right 88.7%
batch     64,    60 steps:      3,840 examples read, loss 0.0986, right 85.8%
batch     64,  2000 steps:    128,000 examples read, loss 0.0573, right 94.2%
```

16 times more examples make the gradient 4 times more accurate (the error goes
from 37.5% to 9.3%, and again from 9.3% to 2.4%). That is the 1/√B at work,
and it makes extra examples a poor bargain; the three training runs show what
to do instead. After 60 steps, batches of 64 have reached about the loss of the
exact gradient (0.0986 against 0.0978), having read 3,800 times fewer pixels.
For the price of one exact step you can take 3,800 rough ones. Take 2,000 and
the loss is 0.0573, with 94.2% of the pixels classified right, having read
115 times fewer pixels than the 60 exact steps. (Exact steps get there too, in
the end: after 10,000 of them, the loss is 0.0555.)

With *one* example the noise is larger than the gradient itself (an error of
150.6%), and still the steps go the right way on average. The noise doesn't fade
as training goes on, though. No weights get every pixel right, so different
pixels pull in different directions even at the minimum, and the weights end up
jittering around it. The cure is to lower the learning rate toward the end of
training (chapter 21).

Large batches have one more thing going for them: a GPU does 64 examples nearly
as fast as one (Part II). In practice, the batch size is mostly a question of
hardware.

## Momentum

In two dimensions, an ill-conditioned loss (see *Step size*) is a long, narrow
valley, steep across and gentle along. The steep direction forces a small
learning rate, and with a small learning rate the progress along the valley is
slow. **Momentum** keeps a running sum of past gradients and follows the sum
instead of the latest gradient:

    v ← β·v + ∂L/∂w
    w ← w − lr · v

At every step the old sum shrinks by the factor β (a number between 0 and 1)
before the new gradient joins it. Across the valley the gradients change sign
from step to step and cancel in the sum; along the valley they agree and pile
up. If the gradient stayed the same forever, v would grow to 1/(1 − β) times
the gradient: 10 times for β = 0.9.

Save as `python/mine/valley.py`. One direction is curved 100 times more than the
other:

```python
import numpy as np

c = np.array([1.0, 100.0])               # curvature: gentle along one axis, steep along the other

def steps(lr, beta):
    """Steps until both coordinates are within 0.001 of the minimum at (0, 0)."""
    w, v = np.array([1.0, 1.0]), np.zeros(2)
    for step in range(1, 100001):
        v = beta * v + c * w             # the gradient of (1/2) * sum of c * w^2 is c * w
        w = w - lr * v
        if np.abs(w).max() < 1e-3 and np.abs(v).max() < 1e-1:
            return step
        if np.abs(w).max() > 1e6:
            return None                  # thrown out of the valley
    return None

for beta in (0.0, 0.5, 0.8, 0.9):
    best = min((s, lr) for lr in np.geomspace(1e-3, 1e-1, 41) if (s := steps(lr, beta)))
    print(f"momentum {beta}: {best[0]:4d} steps at the best learning rate, {best[1]:.3f}")
```

```
$ uv run mine/valley.py
momentum 0.0:  385 steps at the best learning rate, 0.018
momentum 0.5:  113 steps at the best learning rate, 0.028
momentum 0.8:   60 steps at the best learning rate, 0.020
momentum 0.9:  116 steps at the best learning rate, 0.025
```

Each line uses the best learning rate for its β. Momentum at β = 0.8 needs six
times fewer steps than plain descent, 60 instead of 385, and costs one more
stored number per parameter (its entry of v). For such a valley, with a ratio κ
between the curvatures (here κ = 100), plain descent needs a number of steps
that grows like κ, and well-tuned momentum one that grows like √κ. Too much
momentum hurts, though: at 0.9 the weights swing from one wall of the valley to
the other before they settle, and take 116 steps, against 60 at 0.8.

Adam (chapter 21) uses this idea and adds a second one: a separate step size for
each parameter.

## Fill in the code

The neuron's gradient by the chain rule, as `mine/descend.py` has it:
complete `gradient`, and the checks compare it with nudging (central
differences) at several points. `g` is dL/dz: dL/ds times ds/dz, one number
per example.

```python exercise=gradient file=mine/ex_gradient.py
import numpy as np
from neuron import X, y, predict

def gradient(w, b):
    """dL/dw and dL/db, for L = mean((s - y)**2) and s = sigmoid(X @ w + b)."""
    s = predict(w, b)
    g = ___                          # dL/dz, one number per example
    return ___, ___                  # dL/dw (3 numbers), dL/db (one)

if __name__ == "__main__":
    print(gradient(np.zeros(3), 0.0))
```

```python check=gradient
import numpy as np
from neuron import loss
from ex_gradient import gradient

def nudged(w, b, h=1e-6):
    e = np.eye(3) * h
    gw = np.array([(loss(w + e[k], b) - loss(w - e[k], b)) / (2 * h) for k in range(3)])
    return gw, (loss(w, b + h) - loss(w, b - h)) / (2 * h)

def test_it_has_the_shapes_of_w_and_b():
    gw, gb = gradient(np.zeros(3), 0.0)
    assert np.shape(gw) == (3,) and np.ndim(gb) == 0

def test_it_matches_nudging_at_the_start():
    gw, gb = gradient(np.zeros(3), 0.0)
    nw, nb = nudged(np.zeros(3), 0.0)
    assert np.allclose(gw, nw, atol=1e-8) and abs(gb - nb) < 1e-8

def test_it_matches_nudging_anywhere():
    rng = np.random.default_rng(1)
    for _ in range(5):
        w, b = rng.normal(size=3), rng.normal()
        gw, gb = gradient(w, b)
        nw, nb = nudged(w, b)
        assert np.allclose(gw, nw, atol=1e-8) and abs(gb - nb) < 1e-8
```

```python solution=gradient
import numpy as np
from neuron import X, y, predict

def gradient(w, b):
    """dL/dw and dL/db, for L = mean((s - y)**2) and s = sigmoid(X @ w + b)."""
    s = predict(w, b)
    g = 2 / len(y) * (s - y) * s * (1 - s)   # dL/dz, one number per example
    return X.T @ g, np.sum(g)                # dL/dw (3 numbers), dL/db (one)

if __name__ == "__main__":
    print(gradient(np.zeros(3), 0.0))
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-2).

- **P1.** Minimize L(w) = (w − 3)² + 1 by hand. Start at w = 0 with learning rate
  0.1 and take three steps. By what factor does each step shrink the distance
  to 3?
- **P2.** Same L. Which learning rate arrives in one step? From which one on
  does training never arrive?
- **I1.** Predict where w is after 20 steps with learning rates 0.1, 0.5, 0.9,
  1.0 and 1.1. Then write the loop and check. Two of the five end in the same
  place: why?

## Exercises

1. Train for 200 steps with lr = 0.1, 1, 4, 16, 64 and 256. I measured
   final losses of 1.6e-01, 3.9e-02, 9.2e-03, 1.9e-03, 4.1e-04 and 5.0e-01.
   Explain the shape of that list with the table above.
2. Start from `w = np.full(3, 20.0)`. Why does training barely move at first?
   (Look at s · (1 − s) when s is close to 0 or 1.) This is called
   *saturation*.
3. Multiply the first column of X by 100 and retrain. Which learning rates
   still work, and what does that say about scaling your features?

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 4, "Numerical Computation", which covers gradient-based optimization. <https://www.deeplearningbook.org/contents/numerical.html>
- Ruder, "An overview of gradient descent optimization algorithms", 2016: from plain gradient descent to Adam. <https://arxiv.org/abs/1609.04747>
- Dauphin et al., "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization", NeurIPS 2014. <https://arxiv.org/abs/1406.2572>
- Bhatt and Dhall, "Skin segmentation", UCI Machine Learning Repository, 2009. The pixels of `noise.py`. <https://doi.org/10.24432/C5T30C>
- Goh, "Why momentum really works", *Distill*, 2017, with figures you can play with. <https://distill.pub/2017/momentum/>
