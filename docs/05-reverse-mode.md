# 5. The chain rule, run backwards

**Run:** `lake exe perceptron` prints the forward tape and the nodes `grad`
appended. `lake exe check` and `uv run --group test pytest` check every
operation's gradient.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean) (`vjp`, then `grad`)
- **Python:** [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py) (the same names)

Automatic differentiation rests on one old rule, the **chain rule**: the
derivative of a composition (one function applied to the result of another) is
the product of the derivatives of the parts. If z = w·x and L = z², then

    ∂L/∂w = ∂L/∂z · ∂z/∂w = 2z · x

Read it as a chain of nudges: nudge w, and z moves x times as much; nudge z,
and L moves 2z times as much; so a nudge to w moves L 2z · x times as much.

The chain of nudges, with numbers: w = 3 and x = 2, so z = 6 and L = 36. The
program nudges w by smaller and smaller amounts and measures how far z and L
move. Save it as `python/mine/chain.py`:

```python
w, x = 3.0, 2.0
z = lambda w: w * x                 # z = w·x
L = lambda w: z(w) ** 2             # L = z²

if __name__ == "__main__":
    print(f"z = {z(w)}, L = {L(w)}; the chain rule says dL/dw = 2z · x = {2 * z(w) * x}")
    print("nudge of w   z moves   L moves   L moves per unit of w")
    for h in (1.0, 0.1, 0.001, 1e-6):
        print(f"{h:10g}   {z(w + h) - z(w):8.6f}  {L(w + h) - L(w):9.6f}   {(L(w + h) - L(w)) / h:9.4f}")
```

```
$ uv run mine/chain.py
z = 6.0, L = 36.0; the chain rule says dL/dw = 2z · x = 24.0
nudge of w   z moves   L moves   L moves per unit of w
         1   2.000000  28.000000     28.0000
       0.1   0.200000   2.440000     24.4000
     0.001   0.002000   0.024004     24.0040
     1e-06   0.000002   0.000024     24.0000
```

z always moves 2 times as much as w, which is x. L moves per unit of w by 28,
24.4, 24.004 and 24.0000: the closer the nudge gets to nothing, the nearer the
ratio gets to 2z · x = 24, the product of the two links.

## Forward and reverse mode

A computation has its inputs at one end and the loss at the other, and the
chain rule can be applied from either end. **Forward mode** would push
derivatives from the inputs toward the output, one pass per input, which is
hopeless with thousands of parameters (chapter 29's model has 494 million of
them).
**Reverse mode** goes the other way: start from the loss, whose derivative with
respect to itself is 1, and walk the tape backwards. That one pass gives the
gradient of *every* parameter, at a cost of a small constant times one forward
pass, whatever the number of parameters: at most about 5 in theory, by the
Baur–Strassen theorem, and about 3 in practice, since a backward pass costs
about two forward passes. Every neural network is trained with reverse mode for
this reason, and in that setting it goes by the name **backpropagation**.

For a node y = f(x₁, x₂), write ȳ for ∂L/∂y and call it the **adjoint** of y
(in the table below it is g, which is shorter to write). When the walk reaches
y, it passes to each argument's adjoint a contribution

    x̄ᵢ += ȳ · ∂f/∂xᵢ        (a vector-Jacobian product, VJP)

When y and xᵢ are vectors, ∂f/∂xᵢ is a whole matrix of slopes, one for every
pair of an output entry and an input entry, called the **Jacobian**. A VJP
never builds that matrix. For `matvec A x` (y = A·x, with A of shape m×n), the
Jacobian with respect to x is all of A, and the VJP is `Aᵀ·ȳ`, which costs one
more matvec-sized op and creates no new matrix. The whole table is in `vjp`:

| op | adjoint contributions |
|---|---|
| `add a b` | ā += g, b̄ += g |
| `sub a b` | ā += g, b̄ += −g |
| `mul a b` | ā += g⊙b, b̄ += g⊙a |
| `scale c a` | ā += c·g |
| `sigmoid a` (output s) | ā += g⊙s⊙(1−s), reusing the forward output |
| `matvec A x` | Ā += g⊗x, x̄ += Aᵀg |
| `matTvec A y` | Ā += y⊗g, ȳ += A·g |
| `outer u v` | ū += G·v, v̄ += Gᵀu |
| `sum a` | ā += expand(g) |
| `expand a` | ā += sum(g) |

(⊙ is entry-by-entry multiplication; ⊗ is the outer product.)

`sum` and `expand` are each other's VJPs, and so are `matvec` and `matTvec`.
This is the pairing chapter 3 promised: the VJP of a linear operation is its
transpose.

Each row is the chain rule applied to one operation. For `mul`, with y = a·b,
nudging a by δ moves y by b·δ, and so L by g·b·δ, which makes a's slope g·b;
the same argument with a and b swapped gives b's. The `expand` op copies one
number b into B places, so nudging b moves all B copies at once; their effects
add up, and the gradient is the *sum* of g. In `matvec`, x₁ is multiplied by
every entry of A's first column, one per output, so its slope is that column
dotted with g. Do the same for each column and you have written Aᵀ·g.

Each row of the table can be checked against the definition of a slope. For an
operation y = f(x) and an adjoint g that arrives, the program nudges every
entry of every argument and measures how Σ g ⊙ f(x) moves, which is how L would
move if g were ∂L/∂y, then sets the result beside the table's row. Save it as
`python/mine/vjps.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
a, b, g = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4)
A, x, s = rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal()
# name: (the operation, its arguments, the adjoint g that arrives, the contributions the table gives)
table = {
    "add":     (lambda a, b: a + b,           [a, b], g,   [g, g]),
    "sub":     (lambda a, b: a - b,           [a, b], g,   [g, -g]),
    "mul":     (lambda a, b: a * b,           [a, b], g,   [g * b, g * a]),
    "sigmoid": (sigmoid,                      [a],    g,   [g * sigmoid(a) * (1 - sigmoid(a))]),
    "matvec":  (lambda A, x: A @ x,           [A, x], g,   [np.outer(g, x), A.T @ g]),
    "sum":     (np.sum,                       [a],    1.7, [1.7 * np.ones(4)]),
    "expand":  (lambda s: np.full(4, s),      [s],    g,   [g.sum()]),
}

def nudged(f, args, g, k, h=1e-5):
    """Slope of sum(g * f(args)) with respect to every entry of argument k."""
    slopes = np.zeros(np.shape(args[k]))
    for i in np.ndindex(*np.shape(args[k])):
        up = [np.array(v, dtype=float) for v in args]
        down = [v.copy() for v in up]
        up[k][i] += h
        down[k][i] -= h
        slopes[i] = (np.sum(g * f(*up)) - np.sum(g * f(*down))) / (2 * h)
    return slopes

if __name__ == "__main__":
    for name, (f, args, g, rows) in table.items():
        ok = [np.allclose(row, nudged(f, args, g, k), atol=1e-8) for k, row in enumerate(rows)]
        print(f"{name:8}", "  ".join(f"argument {k}: {'matches' if r else 'DIFFERS'}" for k, r in enumerate(ok)))
```

```
$ uv run mine/vjps.py
add      argument 0: matches  argument 1: matches
sub      argument 0: matches  argument 1: matches
mul      argument 0: matches  argument 1: matches
sigmoid  argument 0: matches
matvec   argument 0: matches  argument 1: matches
sum      argument 0: matches
expand   argument 0: matches
```

All eleven contributions match. No Jacobian was built for `matvec`: its two
rows, an outer product and Aᵀ·g, are all the table says, and nudging says the
same.

## The algorithm

`grad` walks the forward tape from the loss down to node 0, and at each node
that has an adjoint it appends that node's VJP nodes to the tape. It **computes
nothing**. Of all the design decisions in the engine, this is the one I'd
defend hardest: the backward pass is nothing but more tape, so everything that
runs or optimizes tapes (the CPU interpreter, the GPU planner, fusion) handles
it for free. JAX works the same way, while PyTorch's eager mode builds its
graph as the code runs and executes the backward functions directly. Chapter 15
fuses forward and backward nodes into one kernel, which works only because both
live on the same tape.

<!-- figure: tape | The perceptron's real tape. Top: the forward nodes the example records. Bottom: the nodes grad appends, read from right to left, starting from ∂L/∂L = 1. d is used twice, so its two contributions are added; X and y get no gradient at all. -->

## Build it: `grad` in twenty lines

Save as `python/mine/mygrad.py`:

```python
from mytape import build, run

def grad(t, loss, params):
    adj = {loss: t.fill(1.0)}                 # d loss / d loss = 1

    def give(a, g):                           # a gradient reaches node a
        adj[a] = t.add(adj[a], g) if a in adj else g

    for i in range(loss, -1, -1):             # from the loss back to the start
        if i not in adj:
            continue
        op, a, extra = t.nodes[i]
        g = adj[i]
        match op:
            case "add":     give(a[0], g); give(a[1], g)
            case "sub":     give(a[0], g); give(a[1], t.scale(-1.0, g))
            case "mul":     give(a[0], t.mul(g, a[1])); give(a[1], t.mul(g, a[0]))
            case "scale":   give(a[0], t.scale(extra, g))
            case "sigmoid": give(a[0], t.mul(g, t.sub(i, t.mul(i, i))))  # s(1 - s) = s - s*s
            case "matvec":  give(a[1], t.mattvec(a[0], g))
            case "expand":  give(a[0], t.sum(g))
            case "sum":     give(a[0], g)     # numpy broadcasts the scalar for us
    return [adj[p] for p in params]

if __name__ == "__main__":
    import descend, neuron as n
    t, loss, w, b = build(len(n.y))
    forward = len(t.nodes)
    dw, db = grad(t, loss, [w, b])
    print(f"{forward} nodes forward, {len(t.nodes) - forward} more for the gradient")
    vals = run(t, {"X": n.X, "y": n.y, "w": n.w, "b": n.b})
    print("tape:   ", vals[dw], vals[db])
    print("formula:", *descend.gradient(n.w, n.b))
```

`adj[i]` is the node that holds node i's adjoint, and the `match` statement is
the table above written in Python. Follow `d = σ(z) − y` through it: node 9 is
`mul %8 %8`, so `give` is called twice for node 8. The first call stores a
contribution and the second records an `add` of the two. That `add` is the `+=`
in the table, and the gradient is wrong without it, because a value used twice
gets the *sum* of the contributions from both uses. This is the multivariate
chain rule, and forgetting it is a common bug (exercise 1 lets you commit it
deliberately).

```
$ uv run mine/mygrad.py
12 nodes forward, 11 more for the gradient
tape:    [-0.0625 -0.0625 -0.0625] 0.0
formula: [-0.0625 -0.0625 -0.0625] 0.0
```

The first output line is the design from the previous section at work: `grad`
added 11 nodes to the 12 already on the tape, and `run` then evaluated all 23
in one loop, forward and backward alike. The tape's gradient matches chapter
2's hand-derived one (the `formula:` line) in every digit, and nobody told the
program about sigmoids composed with squared errors. It knows the VJP of each operation on its own (a
sigmoid, a multiplication) and applies them one node at a time, so if you
change the model in `build`, the gradient follows.

Your version cuts corners on purpose to stay at twenty lines. `sum`'s gradient
should be a vector of copies of g, but the code hands on the scalar and lets
numpy broadcast it. And `matvec` never gives a gradient to the matrix, which is
fine while the matrix is data and wrong as soon as it is a parameter (exercise
3 fills the gap).

## The real one

In LeanGrad's `vjp`, a rule looks like this:

```python
case "sigmoid":
    give(a[0], lambda: t.sigmoid_back(i, g))  # node i already holds sigmoid(a)
```

Unlike yours, LeanGrad records only what's needed. `X` is data, so nobody
wants its gradient, `outer(g, w)`, which would be as big as X itself:
512 MiB at the size of chapter 14's benchmark. `grad` first marks the nodes on
a path to some parameter (`needs`), and `give` takes a `lambda`, so that the
VJP nodes of an unwanted argument are never even recorded. Without this
pruning, the costliest operation in the tape would sit in the backward pass,
and nothing would ever read its result.

The other difference from yours is `sigmoid_back`, one operation where you
recorded three (a `sub` and two `mul`s). It reads the sigmoid's *output*, so
nothing is computed twice, and it becomes one GPU kernel.

## Time and memory

Each VJP costs about as much as its forward op. A linear layer `Y = X·W` needs
both `Ȳ·Wᵀ` and `Xᵀ·Ȳ` on the way back, two matrix products where the forward
pass had one, so training costs about 3× the forward FLOPs (floating-point
operations). That matches the practical factor of about 3 in the first
section, and the same count gives the "6N FLOPs per token" rule for an
N-parameter LLM: 2N forward (a multiply and an add per parameter), 4N backward.

The factor 3 can be counted on a real tape. The program records Y = X·W with
LeanGrad, lets `grad` append the backward pass, and counts 2 FLOPs for each
output entry and inner step of the matrix products in each half, twice: once
with X a parameter, as W is, and once with X data. Save it as
`python/mine/backward.py`:

```python
from leangrad import Tape, grad

def linear(X_is_param, B=8, n=6, k=4):
    t = Tape()
    X = t.param("X", (B, n)) if X_is_param else t.input("X", (B, n))
    W = t.param("W", (n, k))
    loss = t.sum(t.matmul(X, W))
    forward = len(t.nodes)
    grad(t, loss, [X, W] if X_is_param else [W])
    return t, forward

def flops(t, nodes):
    """2 multiply-adds per output entry and inner step of each matrix product."""
    products = [n for n in nodes if n.op.startswith("matmul")]
    return sum(2 * n.numel * t.shape(n.args[0])[0 if n.op == "matmul_tn" else 1] for n in products)

if __name__ == "__main__":
    for name, X_is_param in (("X is a parameter", True), ("X is data", False)):
        t, forward = linear(X_is_param)
        f, b = flops(t, t.nodes[:forward]), flops(t, t.nodes[forward:])
        print(f"{name:17} forward {f} FLOPs, backward {b}: {(f + b) / f:.1f} times the forward pass in all")
```

```
$ uv run mine/backward.py
X is a parameter  forward 384 FLOPs, backward 768: 3.0 times the forward pass in all
X is data         forward 384 FLOPs, backward 384: 2.0 times the forward pass in all
```

With both operands parameters, the backward pass holds two products where the
forward pass held one (Ȳ·Wᵀ and Xᵀ·Ȳ), and the total is 3 times the forward.
When X is data, `grad` doesn't build X's gradient (the pruning described in
*The real one*), the backward pass has one product, and the total is 2 times.

The memory cost comes from the forward values that VJPs read. `sigmoid_back`
reads s, `mul` reads the other factor, and every such value has to stay alive
until the backward pass gets round to it. In LLM training these
**activations** dominate memory, which is why chapter 26 trades them for
recomputation (activation checkpointing).

## Fill in the code

Reverse mode, as `mine/mygrad.py` writes it, with three vector-Jacobian
products to fill in: what a `mul`, a `sigmoid` and a `matvec` node pass back
to their arguments. Each one is new nodes on the tape (`t.mul`, `t.sub`,
`t.mattvec`, ...), not numbers. The checks compare the tape's gradient with
the formula of chapter 2.

```python exercise=grad file=mine/ex_grad.py
from mytape import build, run

def grad(t, loss, params):
    adj = {loss: t.fill(1.0)}                 # d loss / d loss = 1

    def give(a, g):                           # a gradient reaches node a
        adj[a] = t.add(adj[a], g) if a in adj else g

    for i in range(loss, -1, -1):             # from the loss back to the start
        if i not in adj:
            continue
        op, a, extra = t.nodes[i]
        g = adj[i]
        match op:
            case "add":     give(a[0], g); give(a[1], g)
            case "sub":     give(a[0], g); give(a[1], t.scale(-1.0, g))
            case "mul":     give(a[0], ___); give(a[1], ___)
            case "scale":   give(a[0], t.scale(extra, g))
            case "sigmoid": give(a[0], ___)   # node i holds s = sigmoid(x); ds/dx = s - s*s
            case "matvec":  give(a[1], ___)   # z = A x: dL/dx = Aᵀ g
            case "expand":  give(a[0], t.sum(g))
            case "sum":     give(a[0], g)
    return [adj[p] for p in params]
```

```python check=grad
import numpy as np
import neuron as n
from descend import gradient
from mytape import Tape, build, run
from ex_grad import grad

def tape_gradient(w, b):
    t, loss, wn, bn = build(len(n.y))
    dw, db = grad(t, loss, [wn, bn])
    vals = run(t, {"X": n.X, "y": n.y, "w": w, "b": b})
    return vals[dw], vals[db]

def test_mul_on_its_own():
    t = Tape()
    x, y = t.leaf("x"), t.leaf("y")
    dx, dy = grad(t, t.mul(x, y), [x, y])
    vals = run(t, {"x": 3.0, "y": -2.0})
    assert vals[dx] == -2.0 and vals[dy] == 3.0

def test_the_perceptron_matches_the_formula_at_the_start():
    gw, gb = tape_gradient(np.zeros(3), 0.0)
    fw, fb = gradient(np.zeros(3), 0.0)
    assert np.allclose(gw, fw) and np.isclose(gb, fb)

def test_the_perceptron_matches_the_formula_anywhere():
    rng = np.random.default_rng(2)
    for _ in range(4):
        w, b = rng.normal(size=3), rng.normal()
        gw, gb = tape_gradient(w, b)
        fw, fb = gradient(w, b)
        assert np.allclose(gw, fw) and np.isclose(gb, fb)
```

```python solution=grad
from mytape import build, run

def grad(t, loss, params):
    adj = {loss: t.fill(1.0)}                 # d loss / d loss = 1

    def give(a, g):                           # a gradient reaches node a
        adj[a] = t.add(adj[a], g) if a in adj else g

    for i in range(loss, -1, -1):             # from the loss back to the start
        if i not in adj:
            continue
        op, a, extra = t.nodes[i]
        g = adj[i]
        match op:
            case "add":     give(a[0], g); give(a[1], g)
            case "sub":     give(a[0], g); give(a[1], t.scale(-1.0, g))
            case "mul":     give(a[0], t.mul(g, a[1])); give(a[1], t.mul(g, a[0]))
            case "scale":   give(a[0], t.scale(extra, g))
            case "sigmoid": give(a[0], t.mul(g, t.sub(i, t.mul(i, i))))   # node i holds s = sigmoid(x); ds/dx = s - s*s
            case "matvec":  give(a[1], t.mattvec(a[0], g))   # z = A x: dL/dx = Aᵀ g
            case "expand":  give(a[0], t.sum(g))
            case "sum":     give(a[0], g)
    return [adj[p] for p in params]
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-5).

- **P1.** Take chapter 4's tape of (a·b + a)² with a = 2, b = 3. Start with 1 at
  the last node and walk backwards by hand to the gradients of a and b. Which
  node receives two contributions?
- **P2.** y = A·x with A `[64, 3]`, and the gradient ȳ arrives. Using shapes
  alone, which products can give x̄ and Ā?
- **I1.** Check P1 by nudging: compute (f(a + h) − f(a − h)) / 2h with
  h = 10⁻⁵, then the same for b.

## Exercises

1. Break your `grad` on purpose: make `give` overwrite instead of add. By what
   factor is the answer wrong, and why exactly that?
2. Write the VJPs of the operations from chapter 4's exercise: `exp` (reuse the
   output), `log`, and `relu` (needs a mask, 1 where the input is positive).
3. Give your `matvec` its missing gradient, and check it against
   `(loss(X + h) − loss(X − h)) / 2h` for one entry of X.
4. In LeanGrad, add `softmaxCrossEntropy logits label` as **one** op whose VJP
   is `softmax(logits) − onehot(label)`. Composing it from `exp`, `sum` and
   `log` also works. Compare the two tapes' lengths and their numerical behaviour
   for logits around 100. Why do real frameworks fuse this op?
5. Forward mode: write `jvp`, which appends nodes computing ẏ = ∂y/∂x · ẋ in
   tape order. When is forward mode cheaper than reverse? (Count the passes
   needed for a full Jacobian with n inputs and m outputs.)
6. `sigmoidBack` has no VJP, so `grad` can't run twice. Add one and check a
   Hessian-vector product, `grad(⟨grad L, v⟩)`, with central differences.

## Further reading

- Baydin, Pearlmutter, Radul and Siskind, "Automatic differentiation in machine learning: a survey", *JMLR* 18, 2018. The best single overview. <https://arxiv.org/abs/1502.05767>
- Griewank and Walther, *Evaluating Derivatives*, 2nd edition, SIAM, 2008. The reference text on automatic differentiation. <https://doi.org/10.1137/1.9780898717761>
- Baur and Strassen, "The complexity of partial derivatives", *Theoretical Computer Science* 22(3), 1983. The proof that all partial derivatives cost a constant factor more than the function. <https://doi.org/10.1016/0304-3975(83)90110-X>
- Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323, 1986. <https://doi.org/10.1038/323533a0>
