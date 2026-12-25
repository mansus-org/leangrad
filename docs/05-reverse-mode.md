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
tape:    [-0.06875512  0.06177932 -0.01131214] -0.031237005225505227
formula: [-0.06875512  0.06177932 -0.01131214] -0.031237005225505227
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

The memory cost comes from the forward values that VJPs read. `sigmoid_back`
reads s, `mul` reads the other factor, and every such value has to stay alive
until the backward pass gets round to it. In LLM training these
**activations** dominate memory, which is why chapter 26 trades them for
recomputation (activation checkpointing).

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
