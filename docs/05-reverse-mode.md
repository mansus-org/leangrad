# 5. The chain rule, run backwards

**Run:** `lake exe perceptron` prints the forward tape and the nodes `grad`
appended. `lake exe check` and `uv run --group test pytest` check every
operation's gradient.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean) (`vjp`, then `grad`)
- **Python:** [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py) (the same names)

The key ingredient of automatic differentiation is the **chain rule**:
the derivative of a composition is the product of the derivatives of the
parts. If z = w·x and L = z², then

    ∂L/∂w = ∂L/∂z · ∂z/∂w = 2z · x

## Which end to start from

**Forward mode** would push derivatives from inputs to output, once per
input: hopeless with thousands of parameters. **Reverse mode** goes the other
way: start from the loss, whose derivative with respect to itself is 1, and
walk the tape backwards.

For a node y = f(x₁, x₂), write ȳ for ∂L/∂y, called the **adjoint** of y (g in
the tables below). When the walk reaches y, it passes to each argument's
adjoint a contribution

    x̄ᵢ += ȳ · ∂f/∂xᵢ        (a vector-Jacobian product, VJP)

This product never forms the Jacobian. For `matvec A x` (y = A·x, A: m×n) the
Jacobian with respect to x is all of A. The VJP is just `Aᵀ·ȳ`, one more
matvec-sized op. The whole table is in `vjp`:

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

Notice the pairs: `sum` and `expand` are each other's VJPs, and `matvec` and
`matTvec` are too. Each linear map's adjoint is its transpose.

Three rows, worked out:

- **`mul`.** If y = a·b, nudging a by δ moves y by b·δ, and so L by g·b·δ. So
  a's slope is g·b. The same argument with a and b swapped gives b's.
- **`expand`.** One number b is copied into B places. Nudging it moves all B
  copies at once, so the effects add up: the gradient is the *sum* of g.
- **`matvec`.** x₁ is multiplied by every entry of A's first column, one per
  output. Its slope is that column dotted with g. Do this for each column and
  you have written Aᵀ·g.

One pass, in reverse, gives the gradient of *every* parameter at a cost of
a small constant times one forward pass, whatever the number of parameters
(at most about 5 in theory, by the Baur-Strassen theorem; about 3 in
practice, since a backward pass costs about two forward passes). That is
why every neural network is trained with reverse mode, which is also called
**backpropagation**.

## The algorithm

`grad` walks the forward tape from the loss down to node 0. At each node that
has an adjoint, it appends that node's VJP nodes to the tape. It **computes
nothing**. The backward pass is just more tape, so everything that runs or
optimizes tapes (the CPU interpreter, the GPU planner, fusion) handles it for
free. Chapter 15 fuses forward and backward nodes into one kernel, which works
only because both live on the same tape. JAX works the same way; PyTorch's eager
mode instead builds the graph as code runs and executes the backward functions
directly.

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

`adj[i]` is the node that holds node i's adjoint, and `match` is the table
above, typed in. Follow `d = σ(z) − y` through it: node 9 is `mul %8 %8`, so
`give` is called twice for node 8. The first call stores a contribution and the
second records an `add` of the two.

```
$ uv run mine/mygrad.py
12 nodes forward, 11 more for the gradient
tape:    [-0.06875512  0.06177932 -0.01131214] -0.031237005225505227
formula: [-0.06875512  0.06177932 -0.01131214] -0.031237005225505227
```

Every digit of the hand-derived gradient of chapter 2, and we never told the
program about sigmoids composed with squared errors: only about sigmoids, and
about multiplication. Change the model in `build` and the gradient follows.

Yours cuts two corners. `sum`'s gradient should be a vector of copies of g; we
hand on the scalar and let numpy broadcast it. And `matvec` never gives a
gradient to the matrix, which is fine while the matrix is data and wrong as
soon as it is a parameter.

## The real one

In LeanGrad's `vjp`, a rule looks like this:

```python
case "sigmoid":
    give(a[0], lambda: t.sigmoid_back(i, g))  # node i already holds sigmoid(a)
```

Two differences from yours matter:

- **Only what's needed is recorded.** `X` is data, so nobody wants its
  gradient, `outer(g, w)`: as big as X itself, 512 MiB at the benchmark's size.
  `grad` first marks the nodes on a path to some parameter (`needs`), and
  `give` takes a `lambda` so that the VJP nodes of an unwanted argument are
  never even recorded. Without this pruning, the backward pass would contain the
  costliest operation in the tape.
- **`sigmoid_back` is one operation** where you recorded three. It reads the
  sigmoid's *output*, so nothing is computed twice, and it becomes one GPU
  kernel.

The `+=` in the table is the other half of being correct. A value used twice
gets the *sum* of the contributions from both uses. That is the multivariate
chain rule, and forgetting it is a classic bug.

## What it costs

- **Time:** each VJP costs about as much as its forward op. For a linear layer
  `Y = X·W`, both `Ȳ·Wᵀ` and `Xᵀ·Ȳ` are needed, so training costs about 3× the
  forward FLOPs (forward + 2 products). That's the "6N FLOPs per token" rule
  for an N-parameter LLM: 2N forward, 4N backward.
- **Memory:** VJPs read forward values (`sigmoidBack` reads s, `mul` reads the
  other factor). Every such value stays alive until the backward pass uses it.
  In LLM training these **activations** dominate memory. Chapter 27 trades them
  for recomputation (activation checkpointing).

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
   `log` also works. Compare the two tapes' lengths and their numerical behavior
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
