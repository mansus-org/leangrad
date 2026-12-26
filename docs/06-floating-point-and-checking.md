# 6. Trusting numbers: floating point and checking

**Run:** `lake exe check`, or `cd python && uv run --group test pytest`.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Cpu.lean`](../LeanGrad/Cpu.lean) (`run`); [`LeanGrad/GradCheck.lean`](../LeanGrad/GradCheck.lean) (`numericGrad`, `maxRelErr`); [`Examples/Check.lean`](../Examples/Check.lean)
- **Python:** [`python/src/leangrad/cpu.py`](../python/src/leangrad/cpu.py) (`run`); [`python/src/leangrad/gradcheck.py`](../python/src/leangrad/gradcheck.py) (`numeric_grad`, `max_rel_err`); [`python/tests/test_engine.py`](../python/tests/test_engine.py)

Every number in this book so far has been a float, including every gradient
entry that `grad` has produced. Before you trust those numbers, or `grad`
itself, you need to know what a float is and what it does to arithmetic.

## Storing a float

Computers store real numbers as **floating point**: a sign, a few digits (the
*mantissa*) and an exponent, like 6.02 × 10²³ but in binary. A `float32` has 32
bits: 1 for the sign, 8 for the exponent e (stored as e + 127), and 23 for the mantissa (which
chapter 21 calls by its other name, the *fraction*). Together they stand for
the number

    ± 1.m × 2^e        1.m: a 1, the binary point, then the 23 bits of the mantissa

Six, for example, is 110 in binary, which is 1.1 × 2² (the digits after the
point are binary too), so it is stored with the sign +, e = 2 and the mantissa
1000…0. The point always goes after the first 1, so that 1 needn't be stored
(0 and the very tiniest numbers are special cases), and the 23 stored bits give
24 **significant bits**. `float64` has 1 + 11 + 52 bits, and so 53 significant
bits. Since 2²⁴ ≈ 1.7·10⁷ and 2⁵³ ≈ 9·10¹⁵, that makes about 7 decimal
digits for `float32` and about 16 for `float64`.

The same picture tells you how far apart neighbouring floats are. Between 1
and 2, where e = 0, the 23 mantissa bits allow 2²³ evenly spaced values, so
neighbouring float32 values are 2⁻²³ ≈ 1.2·10⁻⁷ apart. Between 2 and 4 the same
2²³ mantissas have twice the distance to cover, so the gap doubles, and it
doubles again at every power of two after that. Marked on a number line, the
float32 values look like a ruler whose marks spread out as you move away from
zero, with as many marks between 1,024 and 2,048 as between 1 and 2. The gap
grows with the numbers but stays the same size *relative* to them, and that is
why the error that matters is the **relative error**: the error divided by the
size of the value.

Rounding to the nearest float is off by at most half a gap, which is at most
2⁻²⁴ ≈ 6·10⁻⁸ of the value in float32. In float64 the gap just above 1 is
2⁻⁵² ≈ 2.2·10⁻¹⁶, and rounding is off by at most 2⁻⁵³ ≈ 1.1·10⁻¹⁶ of the
value. Both bounds come back later in this chapter: the float64 one gives the
best step size for a gradient check, and the float32 one the error to expect
from the GPU.

Every operation rounds its result to a float, and that has some odd
consequences:

- (a + b) + c and a + (b + c) can differ in the last digits. Addition isn't
  associative, so any change in the order of a sum (more threads, a different
  kernel) changes results slightly. "Correct" means "within a tolerance", never
  "bit-identical", unless you fix the order (the engine's GPU sums do).
- Subtracting nearly equal numbers loses digits ("cancellation").
- exp(90) overflows float32: at about 1.2·10³⁹, it is beyond the largest
  float32, about 3.4·10³⁸, and becomes infinity. Softmax and cross-entropy
  subtract a row's maximum before exponentiating for this reason (chapters 18
  and 19).

<!-- figure: floats | Three floating-point formats, drawn to scale. The exponent sets the range; the mantissa sets how many digits survive. bf16 (chapter 21) keeps float32's range and gives up digits. -->

You can see the first two at a Python prompt. `(0.1 + 0.2) + 0.3` gives
`0.6000000000000001`, and `0.1 + (0.2 + 0.3)` gives `0.6`. In float32, adding
1 to 100,000,000 and then subtracting 100,000,000 again gives 0: the 1 was
below the last digit and vanished. The gaps explain why. 10⁸ lies between 2²⁶
and 2²⁷, where neighbouring float32 values are 2²⁶⁻²³ = 8 apart, and
100,000,001 is far closer to 100,000,000 than to the next float up,
100,000,008, so it rounds straight back down.

The same facts, counted. The program counts the float32 values in ranges that
double in width and asks numpy for the gap at the start of each, then repeats
the three odd consequences from the list above. Save it as
`python/mine/floatgaps.py`:

```python
import numpy as np

f32 = np.float32
gap = lambda x: float(np.spacing(f32(x)))                 # distance to the next float32 up
count = lambda lo, hi: int(f32(hi).view(np.int32)) - int(f32(lo).view(np.int32))

if __name__ == "__main__":
    print("range          float32 values in it   gap at its start")
    for lo in (1, 2, 4, 1024, 2 ** 26):
        print(f"[{lo:>8}, {2 * lo:>8})   {count(lo, 2 * lo):>14,}   {gap(lo):16.3g}")
    print((0.1 + 0.2) + 0.3, 0.1 + (0.2 + 0.3))
    print("float32: 1e8 + 1 - 1e8 =", f32(1e8) + f32(1) - f32(1e8))
    with np.errstate(over="ignore"):
        print("exp(90) in float32:", np.exp(f32(90)), "  in float64:", f"{np.exp(90.0):.3e}")
```

```
$ uv run mine/floatgaps.py
range          float32 values in it   gap at its start
[       1,        2)        8,388,608           1.19e-07
[       2,        4)        8,388,608           2.38e-07
[       4,        8)        8,388,608           4.77e-07
[    1024,     2048)        8,388,608           0.000122
[67108864, 134217728)        8,388,608                  8
0.6000000000000001 0.6
float32: 1e8 + 1 - 1e8 = 0.0
exp(90) in float32: inf   in float64: 1.220e+39
```

<!-- figure: c06-gaps | The gap between neighbouring float32 values, from the program, on log axes. It is a staircase: constant within each power of two and doubling at the next, so it stays a fixed fraction of the value (the dotted line is 2⁻²³ times the value). -->

Every range [2ᵉ, 2ᵉ⁺¹) holds the same 8,388,608 = 2²³ values, so the gap
doubles with each range, from 1.19e-07 at 1 to 8 at 2²⁶, and the 1 that was
added to 10⁸ falls into a gap of 8 and vanishes. The last line is the overflow:
float32 has `inf` where float64 has 1.220e+39.

If even addition can't be trusted to the last bit, how do you know that `grad`
is right? The engine has two checks, and both are kept deliberately simple.

## A slow executor you can check by eye

`cpu.run` (`Cpu.run` in Lean) evaluates a tape in float64, one node at a time,
with code simple enough to verify by eye. It makes no attempt to be fast. Its
job is to be the reference: every optimization later in the book (GPU kernels,
scheduling, fusion, the transformer's decoder) is checked against it. When a
fast path disagrees with the reference, the fast path is wrong until proven
otherwise, since the reference is the code you can read line by line. (The
rule's other merit is that it ends arguments quickly.)

## Central differences

The second check needs no cleverness at all. Nudge one entry of a parameter in
both directions and see how the loss moves:

    ∂L/∂x_k ≈ (L(x + h·e_k) − L(x − h·e_k)) / 2h

Here e_k is the vector with a 1 in entry k and 0 everywhere else, so x ± h·e_k
moves entry k alone.

Why both directions, when one would do? Up close, the loss is a straight line
plus a little curvature (chapter 2), and the curvature bends L(x + h·e_k) and
L(x − h·e_k) by the same amount in the same direction, so in their difference
it cancels. A one-sided estimate, (L(x + h·e_k) − L(x)) / h, keeps it, and is
off by an amount proportional to h; the two-sided one is off by an amount
proportional to h², written O(h²). This is the **truncation error**: the error
that comes from nudging by a finite h instead of an infinitely small one.

Floating point adds a rounding error on top. Each loss is off by about ε·|L|,
where ε ≈ 1.1e-16 in float64 (the rounding bound above), and dividing their
difference by 2h turns that into about ε·|L|/h. The total, O(h²) + O(ε/h), is
smallest roughly where the two terms are equal, h² ≈ ε/h, which puts h near
ε^(1/3) ≈ 5e-6. `numericGrad` uses h = 1e-5, and at that h the perceptron's
analytic and numeric gradients agree to about 1e-12, which is as close as
float64 gets.

The check costs two forward passes per parameter entry, so it is for small
problems only. It also runs only the forward part of the tape, so the backward
code it is testing plays no part in the estimate: `grad` is compared with the
definition of the derivative alone.

## Build it: watch the error

Smaller h is better for the approximation and worse for the rounding, and the
theory above puts the balance near 5e-6 in float64. The program below tests
that prediction. It sweeps h from 10⁻¹ down to 10⁻¹¹, first in float64 and
then in float32, and prints the largest error in the gradient of `w`. It
checks the gradient at w = (2, 2, 2) and b = −3, chapter 2's rule with a gentle
slope, rather than at w = 0, where every prediction is exactly ½ and the
rounding errors of the two nudges happen to cancel. Save it as
`python/mine/mycheck.py`:

```python
import numpy as np
from mygrad import grad
from mytape import build, run
import neuron as n

def numeric(tape, loss, env, name, h=1e-5):
    x, out = env[name], np.empty_like(env[name])
    for k in range(x.size):
        step = np.zeros_like(x)
        step.flat[k] = h
        up = run(tape, {**env, name: x + step})[loss]
        down = run(tape, {**env, name: x - step})[loss]
        out.flat[k] = (up - down) / (2 * h)
    return out

if __name__ == "__main__":
    t, loss, w, b = build(len(n.y))
    dw, db = grad(t, loss, [w, b])
    for dtype in (np.float64, np.float32):
        env = {"X": n.X.astype(dtype), "y": n.y.astype(dtype),
               "w": np.full(3, 2.0, dtype), "b": np.array(-3.0, dtype)}
        exact = run(t, env)[dw]
        print(dtype.__name__)
        for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
            err = np.abs(exact - numeric(t, loss, env, "w", h)).max()
            print(f"  h = {h:.0e}   error {err:.1e}")
```

```
$ uv run mine/mycheck.py
float64
  h = 1e-01   error 2.1e-05
  h = 1e-03   error 2.1e-09
  h = 1e-05   error 8.7e-13
  h = 1e-07   error 1.2e-10
  h = 1e-09   error 1.9e-09
  h = 1e-11   error 4.1e-07
float32
  h = 1e-01   error 2.1e-05
  h = 1e-03   error 3.0e-06
  h = 1e-05   error 3.4e-04
  h = 1e-07   error 1.4e-02
  h = 1e-09   error 1.4e-02
  h = 1e-11   error 1.4e-02
```

The float64 half of the output shows both terms of the theory. Going from
h = 0.1 to 0.001 divides the error by 10,000 (2.1e-05 down to 2.1e-09), which
is the h² term at work. Past 10⁻⁵ the error grows as h shrinks, by about 100
for each factor of 100 on average, unevenly from step to step: that is
rounding, ε/h. The best h lies in between, near ε^(1/3).

In float32 the best this sweep reaches is about 3·10⁻⁶, at h = 10⁻³. From
h = 10⁻⁷ on, the error is 0.014, which is the size of the gradient's entries
themselves (each is −0.0138): the nudge is too small to change the loss at all (it falls into the gap
between two neighbouring floats), and the estimate is 0. That is why gradient
checks run in float64, even when training won't.

## Comparing numbers

`maxRelErr a b = max_k |a_k − b_k| / max(1, |a_k|, |b_k|)`: a relative error
for large values, and an absolute one below 1, so that values near zero can't
blow it up. (A plain relative error would find 10⁻²⁰ and 2·10⁻²⁰ wildly
different, and alarm you over two numbers that are both, for all practical
purposes, zero.)

The sizes to expect:

- CPU gradient vs central differences: about 1e-12 (both float64).
- GPU float32 vs CPU float64: about 1e-8 to 1e-6. A float32 sum of n terms
  rounds about n times, so its relative error can reach about n·6e-8 (the
  float32 bound from the start of the chapter, n times over), though it is
  usually nearer √n·6e-8, because the errors partly cancel. The checks allow
  1e-5 (tests) or 1e-4 (the large benchmark).
- GPU fused vs unfused: these also differ at the 1e-8 level, because fusion
  adds numbers in a different order and float addition isn't associative.

Two of these in numbers. The first lines compare 1e-20 with 2e-20 by a plain
relative error and by `max_rel_err`, the metric above (it is in
`leangrad/gradcheck.py`). The table adds up n random numbers in float32, one
after the other, and measures the error against the float64 total. Save it as
`python/mine/compare.py`:

```python
import numpy as np
from leangrad.gradcheck import max_rel_err

def sum_error(n, rng):
    """Relative error of a float32 sum of n numbers, added one after another."""
    x = rng.uniform(0, 1, n)
    return abs(float(np.cumsum(x.astype(np.float32))[-1]) - x.sum()) / x.sum()

if __name__ == "__main__":
    a, b = np.array([1e-20, 5.0]), np.array([2e-20, 5.0])
    print(f"plain relative error of 1e-20 and 2e-20: {abs(a[0] - b[0]) / abs(a[0]):.1f}")
    print(f"max_rel_err of the same arrays: {max_rel_err(a, b):.0e}")

    rng = np.random.default_rng(0)
    print("\n      n   float32 sum error   n·6e-8   √n·6e-8")
    for n in (100, 10_000, 1_000_000):
        print(f"{n:7,d}   {sum_error(n, rng):17.1e}   {n * 6e-8:6.0e}   {n ** 0.5 * 6e-8:7.0e}")
```

```
$ uv run mine/compare.py
plain relative error of 1e-20 and 2e-20: 1.0
max_rel_err of the same arrays: 1e-20

      n   float32 sum error   n·6e-8   √n·6e-8
    100             9.3e-09    6e-06     6e-07
 10,000             7.8e-07    6e-04     6e-06
1,000,000             3.6e-06    6e-02     6e-05
```

<!-- figure: c06-sums | The error of a float32 sum against the number of terms, on log axes, from the program (solid), with the two estimates of the text as dotted lines. The error follows the √n line, brushing it for some n, and stays far below the n line. -->

A plain relative error calls 1e-20 and 2e-20 completely different (1.0), where
`max_rel_err` scores them 1e-20, as it should. The float32 error grows with n,
from 9.3e-09 to 3.6e-06: far more slowly than n·6e-8, and about as fast as
√n·6e-8, which it stays below in these three rows. The checks' tolerances of
1e-5 and 1e-4 sit above the errors you will see.

The engine's GPU reductions use no atomics and add in a fixed order, so each
plan gives the same bits on every run. Reductions built on atomics
(chapter 12), where threads add into one shared total in whatever order they
happen to arrive, have no such guarantee, which is one reason PyTorch has a
"deterministic algorithms" switch.

## In LeanGrad

`gradcheck.py` is your `numeric` with a better comparison, and
`python/tests/test_engine.py` applies it to every operation. Each operation has
one line there that builds a tiny tape around it:

```python
"sigmoid": lambda: (t.sigmoid(A), [A]),
```

and that one line buys it two tests: its gradient against central differences,
and the GPU against the CPU. In the next chapter you add a line of your own.

Here is that check run by hand on the real tape of chapter 4's neuron. The
program asks `grad` for the gradients of `w` and `b`, runs them on the CPU
executor, and compares both with `numeric_grad`, away from the all-zero point.
It also spoils the gradient on purpose, by 1%. Save it as
`python/mine/lgcheck.py`:

```python
import numpy as np
import neuron as n
from realtape import build
from leangrad import cpu, grad
from leangrad.gradcheck import max_rel_err, numeric_grad

t, loss, w, b = build(*n.X.shape)
dw, db = grad(t, loss, [w, b])
env = {"X": n.X, "y": n.y, "w": n.w + 0.1, "b": np.array(0.2)}   # away from the all-zero point

if __name__ == "__main__":
    out = cpu.run(t, env)
    for name, node in (("w", dw), ("b", db)):
        error = max_rel_err(out[node], numeric_grad(t, loss, env, name))
        print(f"{name}: grad against central differences, error {'below 1e-9' if error < 1e-9 else error}")
    error = max_rel_err(1.01 * out[dw], numeric_grad(t, loss, env, "w"))
    print(f"w, with the gradient made 1% too big: error {error:.1e}")
```

```
$ uv run mine/lgcheck.py
w: grad against central differences, error below 1e-9
b: grad against central differences, error below 1e-9
w, with the gradient made 1% too big: error 3.5e-04
```

Both gradients agree with central differences to better than 1e-9. A gradient
1% too big scores 3.5e-04, which is far above that, so the check would catch
it. (The score is small in absolute terms because `max_rel_err` compares
absolutely below 1, and these slopes are about 0.035.)

## Fill in the code

The gradient check of this chapter: complete `numeric`, which nudges one
entry at a time up and down by h and takes the slope between the two runs.
The checks hold it to the tape's exact gradient, and to the accuracy that
only a central difference reaches.

```python exercise=numeric file=mine/ex_numeric.py
import numpy as np
from mytape import run

def numeric(tape, loss, env, name, h=1e-5):
    """d loss / d env[name], entry by entry, by central differences."""
    x, out = env[name], np.empty_like(env[name])
    for k in range(x.size):
        step = np.zeros_like(x)
        step.flat[k] = h
        up = ___                              # the loss with entry k nudged up by h
        down = ___                            # ... and down by h
        out.flat[k] = ___
    return out
```

```python check=numeric
import numpy as np
import neuron as n
from mygrad import grad
from mytape import build, run
from ex_numeric import numeric

t, loss, w, b = build(len(n.y))
dw, db = grad(t, loss, [w, b])
env = {"X": n.X, "y": n.y, "w": np.full(3, 2.0), "b": np.array(-3.0)}
exact = run(t, env)[dw]

def test_it_has_the_shape_of_w():
    assert numeric(t, loss, env, "w").shape == (3,)

def test_it_agrees_with_the_tape_at_h_1e_5():
    assert np.abs(numeric(t, loss, env, "w", 1e-5) - exact).max() < 1e-9

def test_it_is_a_central_difference():
    # A one-sided difference is off by about h; a central one by about h squared.
    assert np.abs(numeric(t, loss, env, "w", 1e-3) - exact).max() < 1e-7
```

```python solution=numeric
import numpy as np
from mytape import run

def numeric(tape, loss, env, name, h=1e-5):
    """d loss / d env[name], entry by entry, by central differences."""
    x, out = env[name], np.empty_like(env[name])
    for k in range(x.size):
        step = np.zeros_like(x)
        step.flat[k] = h
        up = run(tape, {**env, name: x + step})[loss]      # the loss with entry k nudged up by h
        down = run(tape, {**env, name: x - step})[loss]    # ... and down by h
        out.flat[k] = (up - down) / (2 * h)
    return out
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-6).

- **P1.** float32 keeps 24 significant binary digits. What is the first positive
  whole number it can't hold? How far apart are neighbouring float32 values just
  above 1, and near 1,000?
- **I1.** Predict `True` or `False`: `0.5 + 0.25 == 0.75` and `0.1 + 0.2 == 0.3`.
- **I2.** Let `big = np.float32(1e8)`. Predict `big + 1 - big` and
  `big - big + 1`.
- **I3.** Compute the softmax of (1000, 1001) as e^z / Σe^z. What goes wrong?
  Subtract the largest z first and try again.

## Exercises

1. Extend the sweep to every power of ten from 1e-1 to 1e-12 and plot the error
   on log-log axes. Find the V shape, read off both slopes, and check where the
   bottom is.
2. Put a bug in `mygrad.py` (drop the minus sign in `sub`, say) and run the
   check. Which mistakes would it *not* catch?
3. Write a property test: random tapes (random ops on random shapes, a scalar
   loss at the end) must pass the gradient check. A test like this finds bugs
   in VJPs that hand-written cases miss.

## Further reading

- Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1), 1991. <https://doi.org/10.1145/103162.103163>
- IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic*. <https://doi.org/10.1109/IEEESTD.2019.8766229>
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002. Chapter 4 is about the error of summation. <https://doi.org/10.1137/1.9780898718027>
- The Floating-Point Guide, a short practical introduction. <https://floating-point-gui.de/>
