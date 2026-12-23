# 2. Derivatives and gradient descent

How do you make L smaller when you can't see the shape of the function?
Locally, by feel: try to find which direction is "downhill" and take a small
step that way.

The **derivative** of a function at a point is its slope there: how much the
output changes per unit change of the input, for very small changes. For
f(w) = w², the slope at w = 3 is 6: nudging w from 3 to 3.001 changes f by
about 0.006.

With many parameters, each has its own slope: the **partial derivative**
∂L/∂wᵢ is how L changes when only wᵢ moves. Together, the partial derivatives
of all parameters form the **gradient**, written ∇L or ∂L/∂w. It has the same
shape as the parameters, and it points in the direction in which L *increases*
fastest. So stepping against it decreases L fastest:

    w ← w − lr · ∂L/∂w            (gradient descent)

`lr`, the **learning rate**, is the step size. Too small and training crawls;
too large and each step overshoots the valley and L goes up instead (change
`lr` in `Examples/Perceptron.lean` to 40 and watch the loss). The perceptron
uses lr = 4; the language model of chapter 20 uses Adam (chapter 21) with
3·10⁻³.

<!-- figure: descent | Gradient descent on L(w) = (w − 3)² + 1, starting from w = 0 with learning rate 0.3. Each step moves against the slope, so the steps shrink as the curve flattens near the minimum. The values are computed, not sketched. -->

Why does it work? Near a point, any smooth function looks like a straight
line (that's what having a derivative means): L(w + δ) ≈ L(w) + ∇L · δ. With
δ = −lr·∇L, the change is −lr·|∇L|², negative for small lr. Repeat until the
gradient is (nearly) zero: a minimum, or at least a flat spot.

## How big a step

The straight-line picture is only good near the point. What limits the step
is **curvature**: how fast the slope itself changes. The figure's function
shows it exactly. For L(w) = (w − 3)² + 1 the slope is 2(w − 3), so one step
gives

    w − 3  ←  (w − 3) − lr · 2(w − 3)  =  (1 − 2·lr) · (w − 3)

Every step multiplies the distance to the minimum by the same factor,
1 − 2·lr. After ten steps from w = 0:

| lr | factor per step | w after 10 steps |
|---|---|---|
| 0.1 | 0.8 | 2.678: getting there |
| 0.5 | 0 | 3.000: exact after one step |
| 0.9 | −0.8 | 2.678: jumps across the minimum each time, still converges |
| 1.1 | −1.2 | −15.58: each jump lands further away |

The rule for a parabola with curvature c (its second derivative, here 2) is
that descent converges when lr < 2/c. A real loss has a different curvature in
every direction, and one learning rate has to suit them all: the steepest
direction sets the largest lr that is stable, and the flattest one then crawls.
That mismatch, called **ill-conditioning**, is what momentum and Adam
(chapter 21) are designed to soften.

## Build it: gradient descent by hand

For one neuron the gradient can be worked out on paper. Write s = σ(z) for
the predictions. Moving z changes the loss through s, and the slope of the
sigmoid is s(1 − s), so

    ∂L/∂z = 2/B · (s − y) · s · (1 − s)        one number per example
    ∂L/∂w = Xᵀ · ∂L/∂z                          each weight moves every z through its column of X
    ∂L/∂b = sum of ∂L/∂z                        b moves every z equally

Chapter 5 derives these steps properly. For now, the point is that we
don't need to trust them: a slope can always be measured by nudging. Save as
`python/mine/descend.py`:

```python
import numpy as np
from neuron import X, b_true, loss, predict, w, w_true, y, b

def gradient(w, b):
    s = predict(w, b)
    g = 2 / len(y) * (s - y) * s * (1 - s)   # dL/dz, one entry per example
    return X.T @ g, np.sum(g)                # dL/dw, dL/db

def nudged(w, b, h=1e-5):
    e = np.eye(3) * h
    gw = [(loss(w + e[k], b) - loss(w - e[k], b)) / (2 * h) for k in range(3)]
    return np.array(gw), (loss(w, b + h) - loss(w, b - h)) / (2 * h)

if __name__ == "__main__":
    print("formula:", gradient(w, b)[0], gradient(w, b)[1])
    print("nudging:", nudged(w, b)[0], nudged(w, b)[1])
    for step in range(1001):
        if step % 250 == 0:
            print(f"step {step:4d}  loss {loss(w, b):.2e}")
        gw, gb = gradient(w, b)
        w, b = w - 4.0 * gw, b - 4.0 * gb
    print("learned", w.round(3), round(b, 3))
```

`gradient` is the formula, `nudged` measures the same slopes by moving one
parameter at a time, and the loop at the end is all of training.

```
$ uv run mine/descend.py
formula: [-0.06875512  0.06177932 -0.01131214] -0.031237005225505227
nudging: [-0.06875512  0.06177932 -0.01131214] -0.031237005224116206
step    0  loss 9.14e-02
step  250  loss 2.11e-11
step  500  loss 1.40e-19
step  750  loss 9.26e-28
step 1000  loss 7.17e-32
learned [ 1.5 -2.   0.5] 0.5
```

The two agree to about ten digits, and training recovers the teacher's
weights from the data alone. Notice also the signs: ∂L/∂w₁ is negative, so
descent *increases* w₁, toward the teacher's 1.5.

`nudged` needs two loss evaluations per parameter: 8 here, and two million for
a model with a million parameters, per step. `gradient` costs about as much as
one or two evaluations however many parameters there are. That gap is why the
next chapters exist.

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

1. Train for 200 steps with lr = 0.1, 1, 4, 16, 64 and 256. We measured
   final losses of 1.8e-02, 1.0e-04, 9.1e-10, 3.3e-31, 5.5e-03 and 3.4e-02.
   Explain the shape of that list with the table above.
2. Start from `w = np.full(3, 20.0)`. Why does training barely move at first?
   (Look at s · (1 − s) when s is close to 0 or 1.) This is called
   *saturation*.
3. Multiply the first column of X by 100 and retrain. Which learning rates
   still work, and what does that say about scaling your features?

## Further reading

- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 4, "Numerical Computation", which covers gradient-based optimization. <https://www.deeplearningbook.org/contents/numerical.html>
- Ruder, "An overview of gradient descent optimization algorithms", 2016: from plain gradient descent to Adam. <https://arxiv.org/abs/1609.04747>
