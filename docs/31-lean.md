# 31. Lean, for this repository

Lean 4 is two things at once. It is a programming language, and it is a proof
assistant: you can write a program in it, state facts about that program,
prove them, and have the compiler check the proofs as strictly as it checks
the types. So far this repository uses only the first half. The second half is
the long game. The readme at the repository's root sets the goal of proving
the autodiff engine correct, as far as that can be done (formal proofs,
checked by Lean, for the core of the engine; chapter 34 lists the steps). For
now, here is what you need to read the code:

- **`def f (x : Nat) : Nat := x + 1`** defines a function `f`. A type follows
  each colon: the argument `x` is a natural number (`Nat`), and so is the
  result.
- **`structure`** is a record type (a struct), **`inductive`** a tagged union
  (an enum whose cases carry data). `Op` in `Tape.lean` is an inductive with
  one case per operation; `match` picks the case and names its fields.
- **Purity.** Functions can't have side effects. A computation that can
  (print, call C, fail) says so in its type, such as `IO α`, and is written
  with `do`. This takes some getting used to, so the next section goes slowly.
- **Modules.** `module` + `public section` means only public declarations are
  visible to importers. `namespace LeanGrad` prefixes names.
- **FFI** (foreign function interface: calling code written in another
  language). `@[extern "c_name"] opaque f : ...` declares a function
  implemented in C (`gpu/lean_vk.c`), and `@&` marks a borrowed argument.
  *Calling C*, below, explains both.
- **Lake** is the build tool. `lakefile.lean` is itself Lean code: it defines
  the library, the executables, and custom targets that compile GLSL and C.

## Effects and `do`

In Python, any function can print, raise an exception, or quietly change an
object you handed it. A Lean function can do none of that. It computes its
result from its arguments and nothing else, so calling it twice with the same
arguments gives the same answer, every time. Such a function is **pure**. (A
restriction, yes. It is also what lets you reason about a Lean function the
way you would about a function in maths, and the proof at the end of this
chapter depends on exactly that.)

How, then, does a Lean program print anything? A computation that does more
than compute says so in its type, and the engine uses three such types:

- `IO α` may print, read the clock, call C or fail, and then gives a value of
  type α. Every `main` is one, and so is every call into the GPU runtime.
- `Except String α` gives an α or fails with a message. `Cpu.run` returns
  `Except String (Array FloatArray)`: the value of every node, or the reason
  it couldn't compute them. Where Python would raise an exception, Lean hands
  the failure back as a value, and the caller can't get at the α without
  deciding what to do about it.
- `Trace α` may read and extend a tape, or fail, and then gives an α. Every
  builder in `Tape.lean` returns one.

Inside a **`do`** block such computations read like statements.
`let x ← action` runs `action` and names its result `x`; if `action` fails, the
rest of the block is skipped and the whole block fails with the same error,
much as an exception travels up through Python code. `(← action)` does the
same in the middle of an expression, as in
`emit (.add a b) (← sameShape "add" a b)`. And two old friends work inside
`do`: `let mut` declares a variable you can reassign, and `for` writes a loop.

Now the builders. A Python builder appends to `self` and is done. A pure
function has no `self` to change, so it does the honest thing instead: it
takes the tape built so far as an argument, and hands back the longer tape
along with its result. Spelled out, a builder has the type
`Tape → Except String (Var × Tape)`, which reads "from a tape, either an error
or a pair of a `Var` and the new tape". Lean's `StateT` writes such types for
you (`StateT σ m α` is `σ → m (α × σ)`), and `Tape.lean` gives this one a name:

    abbrev Trace := StateT Tape (Except String)

Read it as "a computation that reads and updates a tape, and may fail with a
message". `do` passes the tape from each step to the next behind your back,
which is why the builders in `Tape.lean` read like ordinary code. (When a
builder does need the tape itself, `get` reads it, as in `shapeOf`, and
`modifyGet` swaps in a longer one, as in `emit`.) `.run #[]` starts from an
empty tape and returns the result together with the final tape; `problem` in
`Examples/Perceptron.lean` does exactly that.

`IO`, `Except String` and `Trace` are all **monads**. The word has a fearsome
reputation for something this modest: a type of computation that does
something besides returning a value, with its own rule for chaining one step
to the next. That rule is what `←` uses. `Except` stops at the first failure;
`StateT` passes the state on; `Trace`, being both, does both. You need no more
of the theory than that to read this code. When you meet `Trace Var`, read "a
step that may read and extend the tape, or fail, and then gives a `Var`".

Which leaves `Id.run do`, the most mysterious-looking phrase in the engine and
the dullest monad of all. A pure function sometimes wants a loop and a
variable it updates, and only `do` offers those. But `do` needs a monad to run
in, so Lean provides `Id`, the monad that adds nothing: an `Id α` is an α and
nothing more. `Id.run do ...` runs the block and returns its value, and the
function stays pure, because the only things it updates are local variables
that nothing outside can see. `Tape.pretty` in `Tape.lean` and `sgdStep` in
`Examples/Perceptron.lean` are written this way.

## Calling C

Sooner or later the engine has to talk to a GPU, and the GPU runtime is
written in C. `@[extern "c_name"] opaque f : ...` declares a function with no
Lean body: a call jumps to the C function `c_name`, which `gpu/lean_vk.c`
defines and Lake compiles and links in. These functions all return `IO`, since
they have effects and can fail.

The C side also has to agree with Lean about who frees what. Lean frees memory
by **reference counting**: every object carries a count of the references to
it, and is freed when the count drops to zero. Passing an object to a function
normally gives the function a reference of its own; the count goes up for the
call, and the function must bring it down again when it is done. An argument
marked `@&` is **borrowed** instead. The function may use it during the call,
but must neither keep it nor drop it, so Lean doesn't touch the count at all
(a book you may read in the library's reading room, but not take home, needs
no stamp in it). Every object that `LeanGrad/Gpu/Vulkan.lean` passes to C is
borrowed — the handles, the arrays and the strings — as in

    opaque Program.run (p : @& Program) : IO Unit

and `gpu/lean_vk.c` receives such an argument as a `b_lean_obj_arg`, for
"borrowed".

## Lean beside Python

The quickest way I know to learn to read the engine is to read one function
twice. Here is the matrix-vector product, from the two files that build tapes.
In [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean):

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
inner sizes agree. What differs is where the tape lives: in Python it is
`self`, and in Lean it hides in the result type, `Trace Var`. That is why
reading a shape needs an arrow. In `let sA ← shapeOf A`, `shapeOf A` isn't a
shape yet, only a computation that will look one up in the tape.

More patterns, all from the engine:

| Lean | Python | meaning |
|---|---|---|
| `x ← f a` | `x = t.f(a)` | run a step that may read or extend the tape |
| `pure g` | `g` | a step that only returns a value |
| `.mul a b` | `node.op == "mul"`, `a, b = node.args` | one case of `Op`, with its fields named |
| `needs[·]!` | `lambda i: needs[i]` | a function with a hole for its argument; if i is out of range, `!` reports an error and carries on with a default value |
| `let some g := adj[i]! \| continue` | `if g is None: continue` | an `Option` is `some g` or `none` (Python's `None`): take g out, or do something else |
| `node.op.args.any p` | `any(p(a) for a in node.args)` | |
| `xs.push x` | `xs + [x]` | a new array; Lean reuses the old memory if nobody else holds it (a reference count of 1) |
| `throw s!"…{x}"` | `raise ValueError(f"…{x}")` | fail with a message |

One difference matters more than everything in that table. `vjp` in Lean is a
`match` over the type `Op`, and if a case is missing, the compiler refuses to
build it. The Python `match` is over strings, so a missing rule turns up when
a program reaches it (if you have a test that does). In exchange, the Python
file is shorter and starts instantly, which counts for something when you are
in a hurry.

## Build it: a compiler pass with a proof

The planner drops nodes, reorders them and fuses them, and the tests say the
results are right for the inputs I tried. A proof says it for all of them,
including the ones nobody thought to try. Here is what that looks like at the
size of one page: formulas, their derivative, and a pass that simplifies them.
Save as `python/mine/Simplify.lean`:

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

The derivative of x·x + 3 comes out as (1·x + x·1) + 0, and simplifies to
x + x; at x = 5 both are 10. About the theorem there is no message at all, and
that silence is the good news: Lean accepted it. Had the theorem been false, or
the proof had a gap, this command would have failed.

Read the theorem as a sentence: for every integer v and every formula e, the
simplified formula has the same value. The proof goes by **induction**: assume
it for the parts of a formula, show it for the whole. Every formula is built
from `x` and constants by `add` and `mul`, so that covers them all. `iha` and
`ihb` name the assumptions for the parts a and b. `rfl` means "both sides
compute to the same thing", `split` handles each case of the `match`
separately, `simp` rewrites with known facts, such as 0 + a = a, and `<;>` runs
the step after it on every case that the step before it produced.

Now break the pass on purpose. Change `| .const 1, e => e` to
`| .const 2, e => e`. The program still runs (for `square` it even prints
(10, 10) again, since there is no 2 in it to mishandle), but the theorem fails,
and Lean shows you the case it can't close. No test had to guess the input.

I used integers on purpose, because for floats the theorem is *false*: 0 · e
isn't 0 when e is infinite or NaN, and 0 + (−0) isn't −0. A compiler that
simplifies float code must either give up such rules or, like fast-math
options, accept different answers. Proofs about our engine will have to say
"in real numbers" (chapter 34 sketches how) and deal with rounding separately,
which is a much bigger job than one page.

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
