# 31. Lean, for this repository

Lean 4 is a programming language and a proof assistant. You can write a
program in it, and also state and prove facts about that program, and the
compiler checks the proofs. This repository uses it as a programming language
so far; the readme's long-term goal is to prove the autodiff engine correct.
What you need to read the code:

- **`def f (x : Nat) : Nat := x + 1`** defines a function. Types follow
  colons.
- **`structure`** is a record type (a struct), **`inductive`** a tagged union
  (an enum whose cases carry data). `Op` in `Tape.lean` is an inductive with
  one case per operation; `match` picks the case and names its fields.
- **Purity.** Functions can't have side effects; `IO α` marks a computation
  that can (print, call C, fail).
- **`do` notation** writes such computations sequentially. Inside `do`, the
  following work:
  - `let x ← action` runs an action and names its result;
  - `let mut` and `for` give imperative-style loops (inside `Id.run do` for
    pure code).
- **Monads**, briefly: `Trace := StateT Tape (Except String)` means "a
  computation that reads and updates a tape, and may fail with a message".
  `do` notation hides the plumbing, so the builders in `Tape.lean` read like
  ordinary code.
- **Modules.** `module` + `public section` means only public declarations are
  visible to importers. `namespace LeanGrad` prefixes names.
- **FFI.** `@[extern "c_name"] opaque f : ...` declares a function implemented
  in C (`gpu/lean_vk.c`). Lean objects are reference-counted: `@&` marks a
  borrowed argument.
- **Lake** is the build tool. `lakefile.lean` is itself Lean code: it defines
  the library, the executables, and custom targets that compile GLSL and C.

## Lean beside Python

The fastest way to learn to read the engine is to read one function twice. Here
is the matrix-vector product, from the two files that build tapes. In
[`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean):

```lean
def matvec (A x : Var) : Trace Var := do
  let sA ← shapeOf A
  let sx ← shapeOf x
  match sA, sx with
  | [m, n], [k] => if n == k then emit (.matvec A x) [m] else mismatch "matvec" sA sx
  | _, _ => mismatch "matvec" sA sx
```

And in [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py):

```python
def matvec(self, A: Var, x: Var) -> Var:
    match self.shape(A), self.shape(x):
        case (m, n), (k,) if n == k:
            return self._emit("matvec", (A, x), (m,))
    raise ValueError(f"matvec: incompatible shapes {self.shape(A)} and {self.shape(x)}")
```

Both look at the two shapes, name their parts, and append a node only if the
inner sizes agree. What differs is where the tape is. In Python it is `self`. In
Lean it is hidden in the result type: `Trace Var` says "gives a `Var`, using and
extending a tape on the way, or fails". That is why reading a shape needs an
arrow, `let sA ← shapeOf A`: `shapeOf A` is not a shape but a computation that
will look one up in the tape.

More patterns, all from the engine:

| Lean | Python | meaning |
|---|---|---|
| `x ← f a` | `x = t.f(a)` | run a step that may read or extend the tape |
| `pure g` | `g` | a step that only returns a value |
| `.mul a b` | `node.op == "mul"`, `a, b = node.args` | one case of `Op`, with its fields named |
| `needs[·]!` | `lambda i: needs[i]` | a function with a hole for its argument; `!` stops the program if i is out of range |
| `let some g := adj[i]! \| continue` | `if g is None: continue` | take the value out of an `Option`, or do something else |
| `node.op.args.any p` | `any(p(a) for a in node.args)` | |
| `xs.push x` | `xs + [x]` | a new array; Lean reuses the old memory if nobody else holds it |
| `throw s!"…{x}"` | `raise ValueError(f"…{x}")` | fail with a message |

One difference is worth more than syntax. `vjp` in Lean is a `match` over the
type `Op`, and the compiler rejects it if a case is missing. The Python `match`
is over strings, so a missing rule is found when a program reaches it, if you
have a test that does. In exchange, the Python file is shorter and starts
instantly.

## Build it: a compiler pass with a proof

The planner drops nodes, reorders them and fuses them. Tests say the results
are right for the inputs we tried. A proof says it for all of them. Here is
what that looks like at the size of one page: formulas, their derivative, and a
pass that simplifies them. Save as `python/mine/Simplify.lean`:

```lean
/-- Formulas with one unknown, x. -/
inductive Expr where
  | x
  | const (c : Int)
  | add (a b : Expr)
  | mul (a b : Expr)
  deriving Repr

/-- The value of a formula when x = v. -/
def Expr.eval (v : Int) : Expr → Int
  | .x => v
  | .const c => c
  | .add a b => a.eval v + b.eval v
  | .mul a b => a.eval v * b.eval v

/-- The derivative with respect to x: one rule per operation. -/
def Expr.diff : Expr → Expr
  | .x => .const 1
  | .const _ => .const 0
  | .add a b => .add a.diff b.diff
  | .mul a b => .add (.mul a.diff b) (.mul a b.diff)

/-- Remove `0 + e`, `e + 0`, `0 * e`, `e * 0`, `1 * e` and `e * 1`. -/
def Expr.simplify : Expr → Expr
  | .add a b =>
    match a.simplify, b.simplify with
    | .const 0, e => e
    | e, .const 0 => e
    | a', b' => .add a' b'
  | .mul a b =>
    match a.simplify, b.simplify with
    | .const 0, _ => .const 0
    | _, .const 0 => .const 0
    | .const 1, e => e
    | e, .const 1 => e
    | a', b' => .mul a' b'
  | e => e

def square : Expr := .add (.mul .x .x) (.const 3)  -- x·x + 3

#eval square.diff
#eval square.diff.simplify
#eval (square.diff.eval 5, square.diff.simplify.eval 5)

/-- Simplifying never changes the value, for every formula and every x. -/
theorem simplify_correct (v : Int) (e : Expr) : e.simplify.eval v = e.eval v := by
  induction e with
  | x => rfl
  | const c => rfl
  | add a b iha ihb =>
    simp only [Expr.simplify, Expr.eval]
    split <;> simp_all [Expr.eval] <;> simp [← iha, ← ihb]
  | mul a b iha ihb =>
    simp only [Expr.simplify, Expr.eval]
    split <;> simp_all [Expr.eval] <;> simp [← iha, ← ihb]
```

Check it from the repository root:

```
$ lake env lean python/mine/Simplify.lean
Expr.add (Expr.add (Expr.mul (Expr.const 1) (Expr.x)) (Expr.mul (Expr.x) (Expr.const 1))) (Expr.const 0)
Expr.add (Expr.x) (Expr.x)
(10, 10)
```

The derivative of x·x + 3 comes out as (1·x + x·1) + 0, and simplifies to x +
x. At x = 5 both are 10. There is no message about the theorem, and that is the
good news: Lean accepted it. If the theorem were false, or the proof had a gap,
this command would fail.

Read the theorem as a sentence: for every integer v and every formula e, the
simplified formula has the same value. The proof goes by **induction**: assume
it for the parts of a formula, show it for the whole. `rfl` means "both sides
compute to the same thing", `split` handles each case of the `match`
separately, and `simp` rewrites with known facts, such as 0 + a = a.

Now break the pass. Change `| .const 1, e => e` to `| .const 2, e => e`. The
program still runs, but the theorem fails, and Lean shows the case it can't
close. No test had to guess the input.

This uses integers on purpose. For floats the theorem is *false*: 0 · e isn't 0
when e is infinite or NaN, and 0 + (−0) isn't −0. A compiler that simplifies
float code must either give up such rules or, like fast-math options, accept
different answers. Proofs about our engine will have to say "in real numbers",
and treat rounding separately.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-31).

- **P1.** Differentiate x·x + 3·x with the rules of `diff`, writing down every term,
  zeros and ones included. Then apply the rules of `simplify`. What is left, and what
  is it at x = 2?
- **I1.** Write `diff` in Python for formulas such as `("add", ("mul", "x", "x"), 3)`.
  What does Lean check here that Python doesn't?

## Exercises

1. Add a case `sub` to `Expr`, with its value, its derivative and the rule
   e − 0 = e. Which lines of the proof do you need?
2. Add the rule that two constants are added at compile time. Does the proof
   still go through by itself?
3. State, without proving it, that `prune` in `LeanGrad/Gpu/Plan.lean` doesn't
   change the outputs. What do you need to define first?

## Further reading

- de Moura and Ullrich, "The Lean 4 theorem prover and programming language", CADE-28, 2021. <https://doi.org/10.1007/978-3-030-79876-5_37>
- Christiansen, *Functional Programming in Lean*: Lean as a programming language, from the start. <https://lean-lang.org/functional_programming_in_lean/>
- *Theorem Proving in Lean 4*: the other half, proofs. <https://lean-lang.org/theorem_proving_in_lean4/>
- *The Lean Language Reference*, "Source Files and Modules" (the module system and `public section`) and "Foreign Function Interface". <https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/>, <https://lean-lang.org/doc/reference/latest/Run-Time-Code/Foreign-Function-Interface/>
