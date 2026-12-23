# 2. Reverse mode is a tape transformation

**Read:** `LeanGrad/Autodiff.lean`, twin `python/src/leangrad/autodiff.py`.
**Run:** `lake exe perceptron` prints the forward tape and the backward nodes
`grad` appended. `lake exe check` and `uv run --group test pytest` check every
op's gradient.

## The chain rule, one node at a time

For a scalar loss L and a node y = f(x₁, x₂), the **adjoint** of y is
ȳ = ∂L/∂y. Each argument's adjoint gets a contribution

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

Notice the pairs: `sum` and `expand` are each other's VJPs, and `matvec` and
`matTvec` are too. Each linear map's adjoint is its transpose.

## The algorithm

`grad loss wrt` walks the forward tape from `loss` down to node 0. At each
node that has an adjoint, it appends that node's VJP nodes to the tape. It
**computes nothing**. The backward pass is just more tape, so everything that
runs or optimizes tapes (the CPU interpreter, the GPU planner, fusion) handles
it for free. Lesson 8 fuses forward and backward nodes into one kernel, which
works only because both live on the same tape.

Two details carry the algorithm:

- **`+=` (fan-out).** `%9 = mul %8 %8` reads `d` twice. Each read contributes
  `g⊙d`, and `grad` adds the two with an `add` node. This is the multivariate
  chain rule. Without it, any value used twice gets a wrong gradient.
- **`needs` (pruning).** Only nodes on a path to some `wrt` variable get an
  adjoint. `X` is data, so `outer(g, w)` (the 512 MiB gradient of X) is never
  built. Without pruning, the backward pass would be the costliest op in the
  tape.

## What it costs

- **Time:** each VJP costs about as much as its forward op. For a linear layer
  `Y = X·W`, both `Ȳ·Wᵀ` and `Xᵀ·Ȳ` are needed, so training costs about 3× the
  forward FLOPs (forward + 2 products). That's the "6N FLOPs per token" rule
  for an N-parameter LLM: 2N forward, 4N backward.
- **Memory:** VJPs read forward values (`sigmoidBack` reads s, `mul` reads the
  other factor). Every such value stays alive until the backward pass uses it.
  In LLM training these **activations** dominate memory. Lesson 13 trades them
  for recomputation (activation checkpointing).

## Exercises

1. Write the VJPs of the ops from lesson 1's exercise: `exp` (reuse the
   output), `log`, `tanh` (reuse the output), `relu` (needs a mask, `relu'`).
   Add them to `OPS` in `python/tests/test_engine.py` and to `opTape` in
   `Examples/Check.lean`. The gradient checks tell you if you got them right.
2. Add `softmaxCrossEntropy logits label` as **one** op whose VJP is
   `softmax(logits) − onehot(label)`. Composing it from `exp`, `sum` and `log`
   also works. Compare the two tapes' lengths and their numerical behavior for
   logits around 100. Why do real frameworks fuse this op?
3. Forward mode: write `jvp`, which appends nodes computing
   ẏ = ∂y/∂x · ẋ in tape order. When is forward mode cheaper than reverse?
   (Count the passes needed for a full Jacobian with n inputs and m outputs.)
4. `sigmoidBack` has no VJP, so `grad` can't run twice. Add one and check a
   Hessian-vector product, `grad(⟨grad L, v⟩)`, with central differences.
