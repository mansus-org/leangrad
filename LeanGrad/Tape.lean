module

-- Chapter 4 (docs/04-the-tape.md): a computation is data.
--
-- WHAT THIS FILE IS FOR
--
-- To compute gradients automatically (LeanGrad/Autodiff.lean), a program
-- needs the computation itself as a value it can walk over, not just its
-- result. This file defines that value, the **tape**, and the functions that
-- build one.
--
-- WORDS USED BELOW
--
--   tensor   an n-dimensional array of numbers. A scalar has 0 dimensions, a
--            vector 1, a matrix 2. We store every tensor as one flat array in
--            row-major order: matrix entry (i, j) of an m × n matrix lives at
--            index i * n + j.
--   shape    the list of a tensor's dimensions: [] for a scalar, [n] for a
--            vector of n entries, [m, n] for an m × n matrix.
--   op       an operation on tensors: add two of them, multiply a matrix by a
--            vector, sum all entries, ...
--   node     one step of a computation: an op plus the nodes it reads.
--   tape     the list of nodes, in the order they are computed.
--
-- A tape is also called a Wengert list, or SSA form ("static single
-- assignment": every value is assigned exactly once). Every node names its
-- arguments by the *index* of an earlier node. The perceptron's tape starts
-- like this (`%4` means "the value of node 4"):
--
--     %0 = input X : [256, 16]       a 256 × 16 matrix, fed in from outside
--     %2 = param w : [16]            a vector the training will adjust
--     %4 = matvec %0 %2 : [256]      z0 = X·w
--     %5 = expand %3 : [256]         the scalar b, repeated 256 times
--     %6 = add %4 %5 : [256]         z = X·w + b
--
-- Three things follow from this design:
--
--   * The index IS the node's identity. If %8 is used twice, it is one value
--     read twice, and its gradient collects contributions from both uses.
--   * Nodes can only refer to earlier nodes, so evaluating them in array order
--     is always valid, and there can be no cycles.
--   * Ops work on whole tensors, not single numbers. `X·w` is one node, not
--     4,096 multiplications, so the tape stays short and each node becomes one
--     GPU kernel later (LeanGrad/Gpu/Plan.lean).
--
-- Executors (code that evaluates a tape): LeanGrad/Cpu.lean is the simple
-- reference; LeanGrad/Gpu/Plan.lean runs it on a GPU. Python twin, line for
-- line: python/src/leangrad/tape.py.
--
-- LEAN NOTES FOR NEWCOMERS
--
--   `module` + `public section`   this file uses Lean's module system: only
--                                 what is inside a public section is visible
--                                 to files that import this one.
--   `namespace LeanGrad`          names below are really `LeanGrad.Tape`,
--                                 `LeanGrad.add`, ... (like a C++ namespace).
--   `abbrev T := ...`             a type alias.
--   `inductive`                   a type with several shapes of value, like an
--                                 enum whose cases carry data (a tagged union).
--   `structure`                   a record (a struct with named fields).
--   `def f (x : A) : B := ...`    a function from A to B.
--   `deriving Repr, Inhabited`    ask Lean to generate printing code and a
--                                 default value for the type.

public section

namespace LeanGrad

/-- Row-major dimensions: `[]` is a scalar, `[n]` a vector, `[m, n]` a matrix. -/
abbrev Shape := List Nat

/-- Number of entries of a tensor with this shape: the product of its
dimensions (1 for a scalar, since the product of no numbers is 1). -/
def Shape.numel (s : Shape) : Nat := s.foldl (· * ·) 1

/-- A node id: the index of an earlier node on the tape. -/
abbrev Var := Nat

/-- Every operation a node can perform. The `Var` fields are the indices of
the nodes it reads; the comments give the result in math notation. -/
inductive Op where
  -- Leaves: nodes that read no other node. Their values come from outside,
  -- by name, before each run. `input` is data (never differentiated);
  -- `param` is something we train (weights), so it gets a gradient.
  | input (name : String)        -- fed in by name on every run (data)
  | param (name : String)        -- fed in by name on every run (weights)
  | fill (c : Float)             -- every entry is c
  -- Element-wise ops: entry k of the result depends only on entry k of the
  -- arguments, which must have equal shapes.
  | add (a b : Var)              -- a + b
  | sub (a b : Var)              -- a − b
  | mul (a b : Var)              -- a ⊙ b (entry by entry, not a matrix product)
  | scale (c : Float) (a : Var)  -- c · a
  | sigmoid (a : Var)            -- σ(a) = 1 / (1 + e^(−a)), squashes to (0, 1)
  -- The derivative of sigmoid, needed by the backward pass: σ'(x) = σ(x)(1 − σ(x)),
  -- so given s = σ(x) and an incoming gradient g it computes g ⊙ s ⊙ (1 − s).
  | sigmoidBack (s g : Var)      -- g ⊙ s ⊙ (1 − s) where s = sigmoid(x): the VJP of sigmoid
  -- Linear algebra.
  | matvec (A x : Var)           -- [m, n] · [n]  → [m]       (y_i = Σ_j A_ij x_j)
  | matTvec (A y : Var)          -- [m, n]ᵀ · [m] → [n]       (x_j = Σ_i A_ij y_i)
  | outer (u v : Var)            -- [m] ⊗ [n]     → [m, n]    (M_ij = u_i v_j)
  -- Reductions and broadcasts.
  | sum (a : Var)                -- any shape     → []        (add up every entry)
  | expand (a : Var)             -- []            → the node's shape (copy a scalar everywhere)
  -- Matrix products (chapter 16). Each one's backward pass needs the other two,
  -- so all three are ops (no separate transpose needed).
  | matmul (A B : Var)           -- [m, k] · [k, n]  → [m, n]   (C_ij = Σ_r A_ir B_rj)
  | matmulNT (A B : Var)         -- [m, k] · [n, k]ᵀ → [m, n]   (A·Bᵀ: C_ij = Σ_r A_ir B_jr)
  | matmulTN (A B : Var)         -- [k, m]ᵀ · [k, n] → [m, n]   (Aᵀ·B: C_ij = Σ_r A_ri B_rj)
  -- Transformer ops (chapter 20). They work on [rows, cols] matrices row by
  -- row; in a transformer, row t is token t of the sequence.
  | silu (a : Var)               -- x · σ(x), the activation of SwiGLU feed-forward layers
  | siluBack (a g : Var)         -- g ⊙ silu'(a): the VJP of silu
  | rmsnorm (a : Var)            -- each row divided by its root mean square: x / √(mean(x²) + ε)
  | rmsnormBack (a g : Var)      -- the VJP of rmsnorm
  | causalSoftmax (a : Var)      -- row i: softmax over columns j ≤ i, 0 for j > i (attention)
  | softmaxBack (s g : Var)      -- s ⊙ (g − Σ_j g_j s_j) per row, s = the softmax: its VJP
  | rope (sign : Float) (a : Var) -- rotary position embedding: rotate column pairs of row t by
                                  -- angles ∝ t (sign = −1 rotates back: its own VJP)
  | embed (E ids : Var)          -- row t = row ids[t] of E (a table lookup: token → vector)
  | embedBack (ids g : Var)      -- the VJP of embed: row v = Σ of g's rows t with ids[t] = v
  | crossEntropy (logits ids : Var)        -- per row: −log softmax(row)[ids[t]] (the LM loss)
  | crossEntropyBack (logits ids g : Var)  -- (softmax(row) − onehot(ids[t])) · g[t]: its VJP
  deriving Repr, Inhabited

/-- The nodes an op reads, in order. Pattern matching (`| .add a b => ...`)
picks the case of the `inductive` and names its fields. -/
def Op.args : Op → List Var
  | .input _ | .param _ | .fill _ => []
  | .scale _ a | .sigmoid a | .sum a | .expand a
  | .silu a | .rmsnorm a | .causalSoftmax a | .rope _ a => [a]
  | .add a b | .sub a b | .mul a b | .sigmoidBack a b
  | .matvec a b | .matTvec a b | .outer a b
  | .matmul a b | .matmulNT a b | .matmulTN a b
  | .siluBack a b | .rmsnormBack a b | .softmaxBack a b
  | .embed a b | .embedBack a b | .crossEntropy a b => [a, b]
  | .crossEntropyBack a b c => [a, b, c]

/-- The op's name for printing, with its non-node arguments (names, constants). -/
def Op.label : Op → String
  | .input name => s!"input {name}"
  | .param name => s!"param {name}"
  | .fill c => s!"fill {c}"
  | .scale c _ => s!"scale {c}"
  | .add .. => "add" | .sub .. => "sub" | .mul .. => "mul"
  | .sigmoid _ => "sigmoid" | .sigmoidBack .. => "sigmoidBack"
  | .matvec .. => "matvec" | .matTvec .. => "matTvec" | .outer .. => "outer"
  | .sum _ => "sum" | .expand _ => "expand"
  | .matmul .. => "matmul" | .matmulNT .. => "matmulNT" | .matmulTN .. => "matmulTN"
  | .silu _ => "silu" | .siluBack .. => "siluBack"
  | .rmsnorm _ => "rmsnorm" | .rmsnormBack .. => "rmsnormBack"
  | .causalSoftmax _ => "causalSoftmax" | .softmaxBack .. => "softmaxBack"
  | .rope c _ => s!"rope {c}"
  | .embed .. => "embed" | .embedBack .. => "embedBack"
  | .crossEntropy .. => "crossEntropy" | .crossEntropyBack .. => "crossEntropyBack"

/-- How an op prints: `matvec %0 %2`. (An `instance` teaches Lean's generic
`toString` about our type, like implementing `__str__` in Python.) -/
instance : ToString Op where
  toString op := " ".intercalate (op.label :: op.args.map (s!"%{·}"))

/-- One step of the computation: what it does, and the shape of its result. -/
structure Node where
  op : Op
  shape : Shape
  deriving Repr, Inhabited

/-- The computation: nodes in the order they are computed. `Array` is Lean's
growable array (like a C++ vector or a Python list). -/
abbrev Tape := Array Node

/-- One line per node, `%i = op args : shape`, as in the comment at the top. -/
def Tape.pretty (tape : Tape) : String := Id.run do
  -- `Id.run do` lets us write a loop with mutable local variables (`let mut`)
  -- inside a pure function; nothing outside the function can see the mutation.
  let mut lines := #[]
  for h : i in [0:tape.size] do
    lines := lines.push s!"%{i} = {tape[i].op} : {tape[i].shape}"
  return "\n".intercalate lines.toList

/-! ## Building tapes

Each builder appends one node and returns its id. Shapes are checked here,
once, so the executors can trust them.

Builders run in `Trace`, defined below. A value of type `Trace α` is a
*recipe*: given the tape built so far, it returns either an error message or
a result of type α together with the longer tape. Lean's `do` notation lets
us chain recipes as if they were ordinary statements:

    def perceptron ... : Trace ... := do
      let X ← input "X" [B, n]        -- appends node 0, X := 0
      let w ← param "w" [n]           -- appends node 1, w := 1
      let z ← matvec X w              -- appends node 2 after checking shapes

`←` means "run this recipe and give me its result". `.run #[]` at the end
(see Examples/Perceptron.lean) starts from an empty tape. In Python the same
thing is a `Tape` object whose methods append to a list. -/

/-- A tape-building computation that can fail with an error message.
(`StateT Tape` threads the tape through; `Except String` adds failure.) -/
abbrev Trace := StateT Tape (Except String)

/-- Append a node and return its index (which is the tape's old size). -/
def emit (op : Op) (shape : Shape) : Trace Var :=
  modifyGet fun tape => (tape.size, tape.push { op, shape })

/-- The shape of an existing node, or an error if `v` is not on the tape. -/
def shapeOf (v : Var) : Trace Shape := do
  match (← get)[v]? with  -- `get` reads the current tape; `[v]?` is a bounds-checked lookup
  | some node => pure node.shape
  | none => throw s!"no node %{v}"

private def mismatch (what : String) (sa sb : Shape) : Trace α :=
  throw s!"{what}: incompatible shapes {sa} and {sb}"

/-- The common shape of `a` and `b`; an error if they differ. -/
private def sameShape (what : String) (a b : Var) : Trace Shape := do
  let sa ← shapeOf a
  let sb ← shapeOf b
  if sa == sb then pure sa else mismatch what sa sb

-- Leaves.
def input (name : String) (shape : Shape) : Trace Var := emit (.input name) shape
def param (name : String) (shape : Shape) : Trace Var := emit (.param name) shape
def fill (c : Float) (shape : Shape) : Trace Var := emit (.fill c) shape

-- Element-wise ops: the result has the (common) shape of the arguments.
-- `(← sameShape ...)` runs the check inline and uses its result as the shape.
def add (a b : Var) : Trace Var := do emit (.add a b) (← sameShape "add" a b)
def sub (a b : Var) : Trace Var := do emit (.sub a b) (← sameShape "sub" a b)
def mul (a b : Var) : Trace Var := do emit (.mul a b) (← sameShape "mul" a b)
def scale (c : Float) (a : Var) : Trace Var := do emit (.scale c a) (← shapeOf a)
def sigmoid (a : Var) : Trace Var := do emit (.sigmoid a) (← shapeOf a)
def sigmoidBack (s g : Var) : Trace Var := do
  emit (.sigmoidBack s g) (← sameShape "sigmoidBack" s g)

/-- A · x for a matrix A : [m, n] and a vector x : [n]; the result is [m].
Matching on the two shapes at once checks that A really is a matrix, x
really is a vector, and their inner dimensions agree. -/
def matvec (A x : Var) : Trace Var := do
  let sA ← shapeOf A
  let sx ← shapeOf x
  match sA, sx with
  | [m, n], [k] => if n == k then emit (.matvec A x) [m] else mismatch "matvec" sA sx
  | _, _ => mismatch "matvec" sA sx

/-- Aᵀ · y for A : [m, n] and y : [m]; the result is [n]. Needed by the
backward pass of `matvec` (see LeanGrad/Autodiff.lean). -/
def matTvec (A y : Var) : Trace Var := do
  let sA ← shapeOf A
  let sy ← shapeOf y
  match sA, sy with
  | [m, n], [k] => if m == k then emit (.matTvec A y) [n] else mismatch "matTvec" sA sy
  | _, _ => mismatch "matTvec" sA sy

/-- u ⊗ v for vectors u : [m] and v : [n]: the m × n matrix of all products. -/
def outer (u v : Var) : Trace Var := do
  let su ← shapeOf u
  let sv ← shapeOf v
  match su, sv with
  | [m], [n] => emit (.outer u v) [m, n]
  | _, _ => mismatch "outer" su sv

/-- The sum of every entry of `a`, whatever its shape: a scalar. -/
def sum (a : Var) : Trace Var := do
  let _ ← shapeOf a  -- only checks that `a` exists
  emit (.sum a) []

/-- A scalar copied into every entry of a tensor of the given shape
("broadcasting"). Used to add the bias b to every row: `add z (expand b [B])`. -/
def expand (a : Var) (shape : Shape) : Trace Var := do
  let sa ← shapeOf a
  if sa != [] then throw s!"expand: expected a scalar, got {sa}"
  emit (.expand a) shape

/-! ## Matrix products (chapter 16) -/

/-- A · B for A : [m, k] and B : [k, n]: the [m, n] matrix of row-column dot products. -/
def matmul (A B : Var) : Trace Var := do
  match ← shapeOf A, ← shapeOf B with
  | [m, k], [k', n] => if k == k' then emit (.matmul A B) [m, n] else mismatch "matmul" [m, k] [k', n]
  | sA, sB => mismatch "matmul" sA sB

/-- A · Bᵀ for A : [m, k] and B : [n, k]: dot products of A's rows with B's rows.
Attention scores are this: queries (rows of Q) against keys (rows of K). -/
def matmulNT (A B : Var) : Trace Var := do
  match ← shapeOf A, ← shapeOf B with
  | [m, k], [n, k'] => if k == k' then emit (.matmulNT A B) [m, n] else mismatch "matmulNT" [m, k] [n, k']
  | sA, sB => mismatch "matmulNT" sA sB

/-- Aᵀ · B for A : [k, m] and B : [k, n]: dot products of A's columns with B's columns. -/
def matmulTN (A B : Var) : Trace Var := do
  match ← shapeOf A, ← shapeOf B with
  | [k, m], [k', n] => if k == k' then emit (.matmulTN A B) [m, n] else mismatch "matmulTN" [k, m] [k', n]
  | sA, sB => mismatch "matmulTN" sA sB

/-! ## Transformer ops (chapter 20) -/

/-- ε in rmsnorm: keeps a row of zeros from dividing by zero. Every executor
(CPU, GPU kernel, Python) uses this same value. -/
def rmsEps : Float := 1e-5

/-- RoPE's base: column pair p of a row at position t is rotated by the angle
t · ropeBase^(−2p/cols), so pairs rotate at frequencies from 1 down to 1/base. -/
def ropeBase : Float := 10000

/-- The shape of `a`, which must be a matrix. -/
private def matrixShape (what : String) (a : Var) : Trace Shape := do
  match ← shapeOf a with
  | [m, n] => pure [m, n]
  | s => throw s!"{what}: expected a matrix, got {s}"

def silu (a : Var) : Trace Var := do emit (.silu a) (← shapeOf a)
def siluBack (a g : Var) : Trace Var := do emit (.siluBack a g) (← sameShape "siluBack" a g)
def rmsnorm (a : Var) : Trace Var := do emit (.rmsnorm a) (← matrixShape "rmsnorm" a)
def rmsnormBack (a g : Var) : Trace Var := do
  let _ ← matrixShape "rmsnormBack" a
  emit (.rmsnormBack a g) (← sameShape "rmsnormBack" a g)
def causalSoftmax (a : Var) : Trace Var := do emit (.causalSoftmax a) (← matrixShape "causalSoftmax" a)
def softmaxBack (s g : Var) : Trace Var := do
  let _ ← matrixShape "softmaxBack" s
  emit (.softmaxBack s g) (← sameShape "softmaxBack" s g)

/-- Rotary position embedding of a matrix whose row t is at position t; the
columns are paired (0,1), (2,3), ... so their number must be even. -/
def rope (sign : Float) (a : Var) : Trace Var := do
  let [m, n] ← matrixShape "rope" a | throw "rope: expected a matrix"
  if n % 2 != 0 then throw s!"rope: needs an even number of columns, got {n}"
  emit (.rope sign a) [m, n]

/-- Row t of the result is row `ids[t]` of the table E : [V, d]; `ids` holds
token ids (whole numbers stored as floats). -/
def embed (E ids : Var) : Trace Var := do
  match ← shapeOf E, ← shapeOf ids with
  | [_, d], [t] => emit (.embed E ids) [t, d]
  | sE, sI => mismatch "embed" sE sI

/-- The VJP of `embed` for a table of `rows` rows: g's row t added into row ids[t]. -/
def embedBack (ids g : Var) (rows : Nat) : Trace Var := do
  match ← shapeOf ids, ← shapeOf g with
  | [t], [t', d] => if t == t' then emit (.embedBack ids g) [rows, d] else mismatch "embedBack" [t] [t', d]
  | sI, sG => mismatch "embedBack" sI sG

/-- Per row t of `logits : [T, V]`: −log of the softmax probability of the
right token `ids[t]`. The loss a language model is trained with. -/
def crossEntropy (logits ids : Var) : Trace Var := do
  match ← shapeOf logits, ← shapeOf ids with
  | [t, _], [t'] => if t == t' then emit (.crossEntropy logits ids) [t] else mismatch "crossEntropy" [t] [t']
  | sL, sI => mismatch "crossEntropy" sL sI

def crossEntropyBack (logits ids g : Var) : Trace Var := do
  let s ← shapeOf logits
  let _ ← sameShape "crossEntropyBack" ids g
  emit (.crossEntropyBack logits ids g) s

end LeanGrad

end
