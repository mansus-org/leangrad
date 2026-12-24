# 7. An operation of your own, and a second layer

**You will edit** four Python files. The Lean engine has the same four places,
plus `LeanGrad/Gpu/Plan.lean`, whose `match` its compiler won't let you skip,
and exercise 4 is to add the operation there too.

- **Python:** [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py), [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py), [`python/src/leangrad/cpu.py`](../python/src/leangrad/cpu.py), [`python/tests/test_engine.py`](../python/tests/test_engine.py)
- **Lean:** [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean), [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean), [`LeanGrad/Cpu.lean`](../LeanGrad/Cpu.lean), [`Examples/Check.lean`](../Examples/Check.lean)

So far you have written an engine beside LeanGrad's; now you change LeanGrad's
itself, adding one operation, tanh, for the sake of a new model. One neuron
can't do much. It can't even learn XOR, the two-input function from chapter 1,
while a network with a second layer and tanh between its layers can.

## A function one neuron can't learn

XOR is 1 when exactly one of its two inputs is 1:

| x₁ | x₂ | answer |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

A neuron answers "more than ½" exactly when w₁x₁ + w₂x₂ + b > 0, which is one
side of a straight line. Chapter 1 claimed that no line separates the two 1s
from the two 0s, and adding up what the rows demand proves it. Rows 2 and 3
need w₂ + b > 0 and w₁ + b > 0, so together w₁ + w₂ + 2b > 0. Rows 1 and 4
need b ≤ 0 and w₁ + w₂ + b ≤ 0, so together w₁ + w₂ + 2b ≤ 0. The two can't
both hold, so no choice of w₁, w₂ and b gets all four rows right.

On its own, stacking neurons in layers doesn't help either. As chapter 1
showed, `(X·W)·v` equals `X·(W·v)`, so a stack of linear steps of any depth
collapses into one. What breaks the collapse is a **nonlinear** function between
the steps, applied to each entry:

    h = tanh(X·W)          a hidden layer: H neurons, each looking for its own pattern
    p = σ(h·v + b)         an output neuron that reads the hidden ones

That is a **multi-layer perceptron** (MLP), the kind of network chapter 1's
universal approximation theorem is about: with enough hidden neurons, it can
approximate any continuous function on a bounded region as closely as you like.
The theorem doesn't say whether gradient descent will find the weights, and
exercise 1 measures how often it does.

The nonlinear function above is tanh,
`tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z))`, a sigmoid stretched to (−1, 1),
with tanh(0) = 0. LeanGrad doesn't have it yet; you are about to add it.

## Step 1: the builders

An operation is spread over the engine, a small piece in each file. The first
piece goes in `tape.py`, below `sigmoid_back`:

```python
def tanh(self, a: Var) -> Var:
    """tanh(a), entry by entry: squashes to (-1, 1)."""
    return self._emit("tanh", (a,), self.shape(a))

def tanh_back(self, s: Var, g: Var) -> Var:
    """g * (1 - s * s), where s = tanh(x): the VJP of tanh."""
    return self._emit("tanh_back", (s, g), self._same("tanh_back", s, g))
```

The derivative of tanh is 1 − tanh², so like the sigmoid it can be computed
from the *output*, which the forward pass already has. `_same` checks that the
two shapes are equal and returns that shape.

## Step 2: the values

In `cpu.py`, `run` needs two cases, one for each builder:

```python
case "tanh":
    x = np.tanh(a[0])
case "tanh_back":  # a[0] = s = tanh(x), so tanh'(x) = 1 - s * s
    x = a[1] * (1 - a[0] * a[0])
```

## Step 3: the rule

The rule is one case in `vjp`, in `autodiff.py`:

```python
case "tanh":
    give(a[0], lambda: t.tanh_back(i, g))  # node i already holds tanh(a)
```

## Step 4: prove it

Chapter 6 promised you a line of your own in `test_engine.py`. It goes in
`op_tape`:

```python
"tanh": lambda: (t.tanh(A), [A]),
```

and `"tanh"` goes in the list `OPS`. Then, from `python/`:

```
$ uv run --group test pytest -q -k "test_gradient and tanh"
.                                                                        [100%]
1 passed, 44 deselected in 0.07s
```

The gradient agrees with central differences to better than 10⁻⁷, and the
whole operation took about fifteen new lines. Now make a mistake on purpose:
turn the minus in the `tanh_back` case of `cpu.py` into a plus,
`1 + a[0] * a[0]`, and run the test again. You should see it fail. (Until you
have seen this test fail, you don't know much about it; for all you know, it
checks nothing.)

Put the minus sign back, then run everything that mentions tanh:

```
$ uv run --group test pytest -q -k tanh
FAILED tests/test_engine.py::test_gpu_matches_cpu[tanh] - RuntimeError: unknown kernel tanh
1 failed, 1 passed, 43 deselected in 0.14s
```

The line in `op_tape` gave tanh two tests (chapter 6), and the second,
`test_gpu_matches_cpu[tanh]`, asks the GPU for the same numbers. The GPU has no
kernel called tanh yet. (Without a working Vulkan runtime the test is skipped
instead.) Leave it failing until chapter 12, which writes the kernel.

## Step 5: a network that learns XOR

Save as `python/mine/xor.py`:

```python
import sys
import numpy as np
from leangrad import Tape, cpu, grad

X = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=float)  # last column: always 1
y = np.array([0, 1, 1, 0], dtype=float)
B, H = 4, 4                                      # examples, hidden neurons

def build(hidden):
    t = Tape()
    Xv, yv = t.input("X", (B, 3)), t.input("y", (B,))
    b = t.param("b", ())
    if hidden:
        W = t.param("W", (3, H))
        h = t.tanh(t.matmul(Xv, W))              # [4, 3] times [3, H] is [4, H]
        v = t.param("v", (H,))
        params = {"W": W, "v": v, "b": b}
    else:
        h, v = Xv, t.param("v", (3,))
        params = {"v": v, "b": b}
    p = t.sigmoid(t.add(t.matvec(h, v), t.expand(b, (B,))))
    d = t.sub(p, yv)
    return t, t.scale(1 / B, t.sum(t.mul(d, d))), p, params

if __name__ == "__main__":
    t, loss, p, params = build(hidden="--linear" not in sys.argv)
    grads = grad(t, loss, list(params.values()))
    rng = np.random.default_rng(0)
    values = {name: rng.standard_normal(t.shape(node)) for name, node in params.items()}
    for step in range(2001):
        out = cpu.run(t, {"X": X, "y": y, **values})
        if step % 500 == 0:
            print(f"step {step:4d}  loss {out[loss]:.4f}  answers {out[p].round(2)}")
        for name, g in zip(params, grads):
            values[name] = values[name] - 2.0 * out[g]
```

Check the shapes line by line. X is `[4, 3]`: two inputs and a column of
ones, which gives each hidden neuron a bias without a separate parameter. W
is `[3, 4]`, one *column* per hidden neuron, so h is `[4, 4]`: 4 examples, 4
neurons. `h·v` is `[4]`, one number per example, and from there on it is the
perceptron you know.

First without the hidden layer, then with it:

```
$ uv run mine/xor.py --linear
step    0  loss 0.2821  answers [0.68 0.65 0.7  0.68]
step  500  loss 0.2500  answers [0.5 0.5 0.5 0.5]
step 1000  loss 0.2500  answers [0.5 0.5 0.5 0.5]
step 1500  loss 0.2500  answers [0.5 0.5 0.5 0.5]
step 2000  loss 0.2500  answers [0.5 0.5 0.5 0.5]
$ uv run mine/xor.py
step    0  loss 0.3042  answers [0.85 0.57 0.68 0.46]
step  500  loss 0.0006  answers [0.02 0.97 0.98 0.03]
step 1000  loss 0.0003  answers [0.02 0.98 0.99 0.02]
step 1500  loss 0.0002  answers [0.01 0.99 0.99 0.01]
step 2000  loss 0.0001  answers [0.01 0.99 0.99 0.01]
```

By step 500 the single neuron answers 0.5 on every row, its way of saying "I
don't know", and the loss sits at 0.2500 until the end. No amount of training
helps, because its family of functions doesn't contain the answer. The network
with a hidden layer solves the problem: its loss is down to 0.0006 at step 500,
and it finishes with answers of 0.01, 0.99, 0.99 and 0.01. The training loop
didn't change, and nobody wrote a gradient for this model.

The script draws its starting weights at random (`rng.standard_normal`) instead
of setting them to zero, because of the hidden layer. If all the hidden neurons
start equal, they compute the same thing, get the same gradient and stay equal
forever: four neurons doing the work of one. Random starting values break the
tie. (Exercise 2 starts `W` and `v` at zero and asks you to explain what
happens.)

## The end of Part I

Part I has given you, in small, everything a deep-learning framework does at its
core: a recorded computation, exact gradients, a way to check them, and a loop.
The language model of Part III is this chapter with more operations and more
data. What the engine can't do yet is go fast: `cpu.py` is one processor working
through one node at a time, while a GPU has thousands of lanes that could share
the work. Part II hands it to them.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-7).

- **P1.** Let step(z) be 1 if z > 0 and 0 otherwise. Build XOR from two hidden
  neurons that both compute step(x₁ + x₂ + b), each with its own b, and one output
  neuron. Fill in the table for all four inputs.
- **P2.** Redo this chapter's proof for a step neuron: show that one neuron,
  step(w₁x₁ + w₂x₂ + b), can't do it. Write the four conditions and add up two
  pairs of them.
- **P3.** The derivative of tanh is 1 − tanh². What is the slope where the output
  is 0? And where it is 0.9?
- **I1.** Check your network from P1 on all four inputs.

## Exercises

1. Train with 1, 2, 3 and 4 hidden neurons and several seeds. How often does
   each size succeed? Over 20 seeds I got a loss below 0.01 in 0, 9, 15 and 20
   of the runs. XOR has a solution with 2 hidden neurons, and in 11 of the 20
   two-neuron runs gradient descent didn't find it.
2. Start `W` and `v` at zero. What are the answers after 2,000 steps, and what
   are the gradients at step 0? (Those of `W` and `v` are exactly 0, and `b`'s
   isn't. Explain each.)
3. Add `relu`, max(0, x), as you did `tanh`. The gradient check nudges
   entries by 10⁻⁵: why could it fail near 0, and why does it pass here?
4. Add the same operation to the Lean twin: a case of `Op` with its arguments
   and label and a builder in `LeanGrad/Tape.lean`, a rule in
   `LeanGrad/Autodiff.lean`, the values in `LeanGrad/Cpu.lean`, a dispatch in
   `LeanGrad/Gpu/Plan.lean`, and the name in `Examples/Check.lean`. Lean's
   compiler lists every `match` you forgot; in Python you found out only when
   the code ran.

## Further reading

- Minsky and Papert, *Perceptrons*, MIT Press, 1969: what single-layer
  perceptrons can't compute.
- Cybenko, "Approximation by superpositions of a sigmoidal function", *Mathematics of Control, Signals, and Systems* 2, 1989. <https://doi.org/10.1007/BF02551274>
- Hornik, "Approximation capabilities of multilayer feedforward networks", *Neural Networks* 4, 1991. <https://doi.org/10.1016/0893-6080(91)90009-T>
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 6, "Deep Feedforward Networks", which also starts from XOR. <https://www.deeplearningbook.org/contents/mlp.html>
