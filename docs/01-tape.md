# 1. A computation is data: the tape

**Read:** `LeanGrad/Tape.lean` and its twin `python/src/leangrad/tape.py`.
**Run:** `lake exe perceptron` (nix-shell). It prints the tape first.

## The idea

To differentiate a computation, a program needs the computation as a value it
can inspect. LeanGrad records it as a **tape** (a Wengert list, or SSA: static
single assignment). The tape is an array of nodes. Each node is an op plus the
*indices* of earlier nodes it reads:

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

That is the perceptron's forward pass: `L = mean((σ(X·w + b) − y)²)`.

Three properties make it useful:

- **The index is the identity.** `%8` read twice is one value read twice. The
  backward pass relies on this (lesson 2).
- **Order is a topological sort, by construction.** A node can only name nodes
  that already exist, so cycles can't exist and evaluating in array order
  is always valid.
- **Nodes are tensor ops.** micrograd builds one node per scalar operation:
  about 268 million nodes for `X·w` at the benchmark's size (a multiply and an
  add per entry of X). Here it is one node,
  which becomes one GPU kernel (lesson 6) or part of one (lesson 8).

## How it is built

The builders (`input`, `matvec`, `add`, …) each append one node and return its
index. In Lean they run in `Trace := StateT Tape (Except String)`: a state monad
that threads the tape through and fails on bad shapes. Shapes are checked once
there, so every executor can trust them. In Python, `Tape` is a class whose
methods do the same thing.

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

LeanGrad's tape is the JAX design at toy scale. Everything after this lesson
is a function from tapes to tapes, or from tapes to GPU work.

## Exercises

1. Add element-wise `exp`, `log`, `tanh` and `relu`: an `Op` case, a builder,
   and a case in `Cpu.run` (`LeanGrad/Cpu.lean`, `leangrad/cpu.py`). Forward
   only for now; lesson 2 adds the gradients.
2. Add `matmul : [m, k] · [k, n] → [m, n]`. Then write a 2-layer MLP tape:
   `relu(X·W1 + b1)·w2 + b2`. How many nodes does it take? How many would
   micrograd need for B = 256, n = 16, a hidden layer of 32?
3. `Tape.pretty` prints shapes. Add a function that totals the bytes of every
   node. That is the memory a naive executor needs (lesson 6 brings it down).
