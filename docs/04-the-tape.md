# 4. A computation is data: the tape

**Run:** `lake exe perceptron`, or `uv run examples/perceptron.py` from `python/`
(in nix-shell). Both print the tape first.

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean) (`Op`, `Node`, then the builders from `input` on)
- **Python:** [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (`Node`, then the methods of `Tape`)

In chapter 2 we derived a gradient on paper, for one neuron. Doing that by hand
for every model would be miserable (and for a transformer, a career). A
program can do it instead, exactly, from the code that computes the loss; that
is **automatic differentiation**. There is a catch. A program can only
differentiate a computation it can see, as a value it can inspect, and an
ordinary numpy program hands you its results and keeps the computation to
itself.

## The idea

LeanGrad records a **tape**: an array of nodes, where each node is an
operation plus the *numbers* of the earlier nodes it reads. Here is the
perceptron, `L = mean((σ(X·w + b) − y)²)`:

```
%0 = input X : [256, 16]
%1 = input y : [256]
%2 = param w : [16]
%3 = param b : []
%4 = matvec %0 %2 : [256]        z0 = X·w
%5 = expand %3 : [256]           b broadcast to the batch
%6 = add %4 %5 : [256]           z = X·w + b
%7 = sigmoid %6 : [256]
%8 = sub %7 %1 : [256]           d = σ(z) − y
%9 = mul %8 %8 : [256]
%10 = sum %9 : []
%11 = scale 0.003906 %10 : []    loss = mean(d²)
```

`%4` is node 4, and each line ends with the shape of its result. The format is
old enough to have collected several names: Wengert list (after the author of a
1964 paper in the further reading), SSA (static single assignment), jaxpr in
JAX, FX graph in PyTorch's compiler.

What makes such a humble list useful? First, **the index is the identity**:
`%8` read twice is one value read twice, and the backward pass relies on that
(chapter 5). Second, **the order is a topological sort, by construction**. A
node can only name nodes that already exist, so every node comes after
everything it reads (that is what *topological* means here), cycles can't
exist, and evaluating in array order is always valid. And third, **the nodes are
tensor ops**. micrograd, Karpathy's tiny autodiff library (in the further
reading), builds one node per scalar operation, which for `X·w` at the size of
chapter 14's benchmark comes to about 268 million nodes: a multiply and an add
per entry of X. Here it is one node, which becomes one GPU kernel (chapter 13)
or part of one (chapter 15).

## Build it: a tape and its interpreter

Your own version fits on a page, so let's write it. Save as
`python/mine/mytape.py`:

```python
import numpy as np

class Tape:
    def __init__(self):
        self.nodes = []                       # (op, args, constant or name)

    def emit(self, op, *args, extra=None):
        self.nodes.append((op, args, extra))
        return len(self.nodes) - 1            # the new node's number

    def leaf(self, name):    return self.emit("leaf", extra=name)
    def fill(self, c):       return self.emit("fill", extra=c)
    def add(self, a, b):     return self.emit("add", a, b)
    def sub(self, a, b):     return self.emit("sub", a, b)
    def mul(self, a, b):     return self.emit("mul", a, b)
    def scale(self, c, a):   return self.emit("scale", a, extra=c)
    def sigmoid(self, a):    return self.emit("sigmoid", a)
    def matvec(self, A, x):  return self.emit("matvec", A, x)
    def mattvec(self, A, y): return self.emit("mattvec", A, y)
    def sum(self, a):        return self.emit("sum", a)
    def expand(self, a, n):  return self.emit("expand", a, extra=n)

def run(tape, env):
    vals = []
    for op, args, extra in tape.nodes:
        a = [vals[i] for i in args]
        match op:
            case "leaf":    v = np.asarray(env[extra])
            case "fill":    v = np.asarray(extra)
            case "add":     v = a[0] + a[1]
            case "sub":     v = a[0] - a[1]
            case "mul":     v = a[0] * a[1]
            case "scale":   v = extra * a[0]
            case "sigmoid": v = 1 / (1 + np.exp(-a[0]))
            case "matvec":  v = a[0] @ a[1]
            case "mattvec": v = a[0].T @ a[1]
            case "sum":     v = np.sum(a[0])
            case "expand":  v = np.full(extra, a[0])
        vals.append(v)
    return vals

def build(B):
    t = Tape()
    X, y, w, b = t.leaf("X"), t.leaf("y"), t.leaf("w"), t.leaf("b")
    z = t.add(t.matvec(X, w), t.expand(b, B))
    d = t.sub(t.sigmoid(z), y)
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    return t, loss, w, b

if __name__ == "__main__":
    import neuron as n
    t, loss, w, b = build(len(n.y))
    for i, (op, args, extra) in enumerate(t.nodes):
        print(f"%{i} = {op}", *(f"%{a}" for a in args), "" if extra is None else extra)
    vals = run(t, {"X": n.X, "y": n.y, "w": n.w, "b": n.b})
    print(f"tape: {vals[loss]:.6f}   by hand: {n.loss(n.w, n.b):.6f}")
```

The program has the same pieces as LeanGrad:

- **The builders** (`add`, `matvec`, …) compute nothing. They append a node and
  return its number. When `build` says `t.matvec(X, w)`, `X` and `w` are the
  integers 0 and 2.
- **`run`** goes through the list once, in order, and keeps every result in
  `vals`. Because a node only reads earlier nodes, its inputs are always
  ready.
- **`build`** is the model. It looks like the numpy version and does
  something else entirely: it returns a description of the computation, which
  we can run, print, transform, or hand to a GPU.

```
$ uv run mine/mytape.py
%0 = leaf X
%1 = leaf y
%2 = leaf w
%3 = leaf b
%4 = matvec %0 %2 
%5 = expand %3 64
%6 = add %4 %5 
%7 = sigmoid %6 
%8 = sub %7 %1 
%9 = mul %8 %8 
%10 = sum %9 
%11 = scale %10 0.015625
tape: 0.091368   by hand: 0.091368
```

Twelve nodes, the same as LeanGrad's, and the same loss as in chapter 1. Now we
have a tape.

## The real one

Open `python/src/leangrad/tape.py` next to yours, and you'll find that it
differs in three ways:

- It has more operations, for the transformer of Part III.
- Leaves come in two kinds, `input` (data) and `param` (what we train).
- Every node has a shape, checked by the builder. In yours, a wrong shape shows
  up as a numpy error when the tape runs, or worse, broadcasts into a wrong
  answer. In LeanGrad it is an error on the line that recorded the node, so
  every executor can trust the shapes.

A builder in the real file is as short as yours:

```python
def sigmoid(self, a: Var) -> Var:
    return self._emit("sigmoid", (a,), self.shape(a))
```

In Lean, the builders run in `Trace := StateT Tape (Except String)`, a *state
monad* (the word is more frightening than the thing), which passes the tape
along from line to line and stops at the first bad shape. Chapter 31 explains
the notation.

```lean
def perceptron (B n : Nat) : Trace (Var × Array Var) := do
  let X ← input "X" [B, n]
  ...
  let z ← add (← matvec X w) (← expand b [B])
```

## How others do it

- **PyTorch** records its autograd graph as you run eager code (define-by-run).
  The graph lives in C++ objects hanging off the tensors, not in a list you
  can print. `torch.compile` re-traces Python into an FX graph, which is a
  tape like this one.
- **JAX** traces a function with abstract values into a *jaxpr*. A jaxpr is an
  SSA list of primitive ops, close to this tape. `grad`, `jit` and `vmap` are
  transformations of jaxprs.

LeanGrad's tape is the JAX design at toy scale. Everything after this chapter
is a function from tapes to tapes, or from tapes to GPU work, starting with the
backward pass in the next one.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-4).

- **P1.** Write the tape of (a·b + a)² for a = 2 and b = 3: one line per node,
  with its operation, the numbers of its inputs, and its value. Keep the tape;
  chapter 5 walks it backwards.
- **P2.** How many operations does a·b + a·b take if you record it as it is
  written? How many if you record a·b once and use it twice?
- **I1.** Put P1's tape in a Python list of tuples such as `("mul", 0, 1)`, and
  write the loop that computes every value. Six lines are enough.

## Exercises

1. Add `exp`, `log` and `relu` to your tape and to `run`. Forward only for now;
   chapter 5 adds the gradients.
2. Record a wrong shape on purpose, `t.matvec(w, X)`, in your tape and in
   LeanGrad's. Compare when each one complains and what it says.
3. LeanGrad has `matmul : [m, k] · [k, n] → [m, n]`. Write the tape of a
   2-layer network, `relu(X·W1 + b1)·w2 + b2`. How many nodes does it take? How
   many would micrograd need for B = 256, n = 16 and a hidden layer of 32?
4. `Tape.pretty` prints shapes. Add a function that totals the bytes of every
   node. That is the memory a naive executor needs (chapter 13 brings it down).

## Further reading

- Wengert, "A simple automatic derivative evaluation program", *Communications of the ACM* 7(8), 1964. The tape, sixty years ago. <https://doi.org/10.1145/355586.364791>
- Karpathy, micrograd: reverse mode on scalars in about a hundred lines. <https://github.com/karpathy/micrograd>
- JAX documentation, "Understanding jaxprs" and "Autodidax: JAX core from scratch". <https://docs.jax.dev/en/latest/jaxpr.html>, <https://docs.jax.dev/en/latest/autodidax.html>
- PyTorch documentation, "Autograd mechanics" (define-by-run) and torch.fx (graphs for the compiler). <https://docs.pytorch.org/docs/stable/notes/autograd.html>, <https://docs.pytorch.org/docs/stable/fx.html>
