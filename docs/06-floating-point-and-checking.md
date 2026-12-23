# 6. Trusting numbers: floating point and checking

**Run:** `lake exe check`, or `cd python && uv run --group test pytest`.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Cpu.lean`](../LeanGrad/Cpu.lean) (`run`); [`LeanGrad/GradCheck.lean`](../LeanGrad/GradCheck.lean) (`numericGrad`, `maxRelErr`); [`Examples/Check.lean`](../Examples/Check.lean)
- **Python:** [`python/src/leangrad/cpu.py`](../python/src/leangrad/cpu.py) (`run`); [`python/src/leangrad/gradcheck.py`](../python/src/leangrad/gradcheck.py) (`numeric_grad`, `max_rel_err`); [`python/tests/test_engine.py`](../python/tests/test_engine.py)

Computers store real numbers as **floating point**: a sign, a few digits (the
*mantissa*) and an exponent, like 6.02 × 10²³ but in binary. `float32` keeps
about 7 decimal digits and `float64` about 16. Every operation rounds, which
has odd consequences:

- (a + b) + c and a + (b + c) can differ in the last digits. Addition isn't
  associative, so any change in the order of a sum (more threads, a different
  kernel) changes results slightly. "Correct" means "within a tolerance", never
  "bit-identical", unless you fix the order (our GPU sums do).
- Subtracting nearly equal numbers loses digits ("cancellation").
- exp(90) overflows float32. Softmax and cross-entropy subtract a row's
  maximum before exponentiating for this reason (chapters 18 and 19).

<!-- figure: floats | Three floating-point formats, drawn to scale. The exponent sets the range; the mantissa sets how many digits survive. bf16 (chapter 21) keeps float32's range and gives up digits. -->

You can see the first two in a Python prompt. `(0.1 + 0.2) + 0.3` gives
`0.6000000000000001` and `0.1 + (0.2 + 0.3)` gives `0.6`. And in float32,
adding 1 to 100,000,000 and subtracting 100,000,000 again gives 0: the 1 was
below the last digit and vanished.

So how do we know `grad` is right? Two ways.

## A slow, obviously correct executor

`cpu.run` (`Cpu.run` in Lean) evaluates a tape in float64, one node at a
time, with code a reader can verify by eye. It is not meant to be fast. Every
optimization later in the book (GPU kernels, scheduling, fusion, the
transformer's decoder) is checked against it. When a fast path disagrees with
the reference, the fast path is wrong until proven otherwise.

## Central differences

The second way needs no cleverness at all. Nudge one entry of a parameter in
both directions and see how the loss moves:

    ∂L/∂x_k ≈ (L(x + h·e_k) − L(x − h·e_k)) / 2h

The Taylor terms of order h cancel, so the truncation error is O(h²).
Floating point adds a rounding error of about ε·|L|/h, where ε ≈ 1.1e-16 in
float64. The total, O(h²) + O(ε/h), is smallest near h ≈ ε^(1/3) ≈ 5e-6.
`numericGrad` uses h = 1e-5. The perceptron's analytic gradients agree to
about 1e-12, which is as close as float64 gets.

It costs two forward passes per parameter entry, so it is only for small
problems. It also only runs the forward part of the tape: it checks `grad`
against the definition of the derivative, not against itself.

## Build it: watch the error

How should you choose h? Smaller is better for the approximation and worse for
the rounding. Measure it. Save as `python/mine/mycheck.py`:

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
               "w": np.zeros(3, dtype), "b": np.array(0.0, dtype)}
        exact = run(t, env)[dw]
        print(dtype.__name__)
        for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
            err = np.abs(exact - numeric(t, loss, env, "w", h)).max()
            print(f"  h = {h:.0e}   error {err:.1e}")
```

```
$ uv run mine/mycheck.py
float64
  h = 1e-01   error 3.6e-05
  h = 1e-03   error 3.6e-09
  h = 1e-05   error 5.9e-13
  h = 1e-07   error 9.4e-11
  h = 1e-09   error 8.0e-09
  h = 1e-11   error 1.0e-06
float32
  h = 1e-01   error 3.6e-05
  h = 1e-03   error 1.6e-06
  h = 1e-05   error 5.4e-04
  h = 1e-07   error 6.9e-02
  h = 1e-09   error 6.9e-02
  h = 1e-11   error 6.9e-02
```

Both halves of the theory are visible. In float64, going from h = 0.1 to
0.001 divides the error by 10,000: that is the h² term. Past 10⁻⁵ the error
grows by about 100 each time h shrinks by 100: that is rounding, ε/h. In between
is the best value, near ε^(1/3).

In float32 the best this sweep reaches is about 10⁻⁶, and from h = 10⁻⁷ on
the error is 0.069, which is the largest entry of the gradient itself: the
nudge is too small to change the loss at all, and the estimate is simply 0.
That is why gradient checks run in float64, even when training won't.

## Comparing numbers

`maxRelErr a b = max_k |a_k − b_k| / max(1, |a_k|, |b_k|)`: a relative error
for large values, and an absolute one below 1, so values near zero don't
blow it up.

Expected sizes:

- **CPU gradient vs central differences:** about 1e-12 (both float64).
- **GPU float32 vs CPU float64:** about 1e-8 to 1e-6. A float32 sum of n terms
  carries a relative error up to about n·6e-8 (usually √n times that). The
  checks allow 1e-5 (tests) or 1e-4 (the large benchmark).
- **GPU fused vs unfused:** they also differ at the 1e-8 level, because fusion
  adds numbers in a different order. Floating-point addition is not
  associative, so any change of schedule changes the last bits. This is why
  "bitwise identical" is a much stronger promise than "correct".

Our GPU reductions add in a fixed order (no atomics), so each plan gives the
same bits on every run. Atomics-based reductions don't, which is one reason
PyTorch has a "deterministic algorithms" switch.

## In LeanGrad

`gradcheck.py` is your `numeric` with a better comparison, and
`python/tests/test_engine.py` applies it to every operation. Each has one
line that builds a tiny tape around it:

```python
"sigmoid": lambda: (t.sigmoid(A), [A]),
```

and gets two tests for that line: its gradient against central differences, and
the GPU against the CPU. In the next chapter you add a line.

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
   loss at the end) must pass the gradient check. It finds bugs in VJPs that
   hand-written cases miss.

## Further reading

- Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1), 1991. <https://doi.org/10.1145/103162.103163>
- IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic*. <https://doi.org/10.1109/IEEESTD.2019.8766229>
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002. Chapter 4 is about the error of summation. <https://doi.org/10.1137/1.9780898718027>
- The Floating-Point Guide, a short practical introduction. <https://floating-point-gui.de/>
