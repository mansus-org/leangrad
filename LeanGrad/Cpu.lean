module

public import LeanGrad.Tape

-- Chapter 6 (docs/06-floating-point-and-checking.md): the reference interpreter.
--
-- WHAT THIS FILE IS FOR
--
-- Before making anything fast, we need something we trust to be correct.
-- `Cpu.run` evaluates a tape on the CPU in 64-bit floats ("double
-- precision"), one node at a time, with loops simple enough to verify by
-- reading them. It is slow on purpose: no tricks, no parallelism.
--
-- Everything faster in this repository (GPU kernels, scheduling, fusion) is
-- tested by comparing its output with this file's. When the two disagree,
-- the fast path is assumed wrong until proven otherwise. The gradient check
-- (LeanGrad/GradCheck.lean) also uses it, to compute derivatives the slow,
-- obviously correct way.
--
-- HOW TENSORS ARE STORED
--
-- Every value is a `FloatArray` (a flat array of 64-bit floats), row-major:
-- an m × n matrix A has entry (i, j) at index i * n + j, row after row:
--
--     A = | a b c |    stored as   [a, b, c, d, e, f]
--         | d e f |                 index of e = 1 * 3 + 1 = 4
--
-- Python twin: python/src/leangrad/cpu.py (numpy does the loops there).

public section

namespace LeanGrad

/-- Values of the `input`/`param` leaves, by name: flattened, row-major.
For example `[("X", ...), ("w", ...)]`. -/
abbrev Env := List (String × FloatArray)

namespace Cpu

/-- The array [f 0, f 1, ..., f (n-1)]: a tensor of n entries, entry k = f k. -/
private def build (n : Nat) (f : Nat → Float) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity n
  for i in [0:n] do
    out := out.push (f i)
  return out

/-- f 0 + f 1 + ... + f (n-1), added left to right. -/
private def sumUpTo (n : Nat) (f : Nat → Float) : Float := Id.run do
  let mut s := 0
  for i in [0:n] do
    s := s + f i
  return s

/-- Dimension `k` of a shape (0 if it has fewer dimensions). -/
private def dims (s : Shape) (k : Nat) : Nat := s.getD k 0

/-- The logistic function σ(x) = 1 / (1 + e^(−x)). -/
private def sigma (x : Float) : Float := 1 / (1 + Float.exp (-x))

/-- Token id number `t` of an ids vector (whole numbers stored as floats). -/
private def token (ids : FloatArray) (t : Nat) : Nat := ids[t]!.toUInt64.toNat

/-- 1 / √(mean of row i's squares + ε), for a matrix with `cols` columns. -/
private def rms (x : FloatArray) (i cols : Nat) : Float :=
  1 / Float.sqrt (sumUpTo cols (fun j => x[i * cols + j]! * x[i * cols + j]!) / cols.toFloat + rmsEps)

/-- log Σ_j exp(row i), computed as max + log Σ exp(x − max) so that no exp overflows. -/
private def logSumExp (x : FloatArray) (i cols : Nat) : Float :=
  let mx := (List.range cols).foldl (fun m j => max m x[i * cols + j]!) (-1 / 0)
  mx + Float.log (sumUpTo cols fun j => Float.exp (x[i * cols + j]! - mx))

/-- The value of every node, in tape order. Fails if a leaf has no value in
`env` or has the wrong number of entries.

The loop is the whole interpreter: for each node, look up its arguments'
values (computed earlier, because arguments always have smaller indices),
compute its value, and append it. The `match` has one case per op, written
as the math in LeanGrad/Tape.lean says. `[k]!` is array indexing that panics
on an out-of-bounds index (shapes were checked when the tape was built). -/
def run (tape : Tape) (env : Env) : Except String (Array FloatArray) := do
  let mut vals : Array FloatArray := Array.emptyWithCapacity tape.size
  for node in tape do
    let arg := fun (v : Var) => vals[v]!  -- the value of an earlier node
    let shape := fun (v : Var) => tape[v]!.shape
    let n := node.shape.numel             -- how many entries this node has
    let out ← match node.op with
      | .input name | .param name =>
        match env.lookup name with
        | none => throw s!"no value for {name}"
        | some x =>
          if x.size == n then pure x else throw s!"{name}: expected {n} values, got {x.size}"
      | .fill c => pure (build n fun _ => c)
      | .add a b => pure (build n fun k => (arg a)[k]! + (arg b)[k]!)
      | .sub a b => pure (build n fun k => (arg a)[k]! - (arg b)[k]!)
      | .mul a b => pure (build n fun k => (arg a)[k]! * (arg b)[k]!)
      | .scale c a => pure (build n fun k => c * (arg a)[k]!)
      | .sigmoid a => pure (build n fun k => 1 / (1 + Float.exp (-(arg a)[k]!)))
      | .sigmoidBack s g => pure (build n fun k =>
          let y := (arg s)[k]!   -- y = σ(x), so σ'(x) = y (1 − y)
          (arg g)[k]! * y * (1 - y))
      | .matvec A x =>
        -- Row i of the result: the dot product of row i of A with x.
        let cols := (arg x).size
        pure (build n fun i => sumUpTo cols fun j => (arg A)[i * cols + j]! * (arg x)[j]!)
      | .matTvec A y =>
        -- Entry j of the result: column j of A dotted with y. A has n columns
        -- here (n is this node's size), so A[i, j] is at i * n + j.
        let rows := (arg y).size
        pure (build n fun j => sumUpTo rows fun i => (arg A)[i * n + j]! * (arg y)[i]!)
      | .outer u v =>
        -- Entry k of the m × n result is (row k / cols, column k % cols).
        let cols := (arg v).size
        pure (build n fun k => (arg u)[k / cols]! * (arg v)[k % cols]!)
      | .sum a => pure (build 1 fun _ => sumUpTo (arg a).size fun k => (arg a)[k]!)
      | .expand a => pure (build n fun _ => (arg a)[0]!)
      -- Matrix products. The result is [rows, cols]; k is the inner dimension.
      | .matmul A B =>
        let (cols, k) := (dims node.shape 1, dims (shape A) 1)
        pure (build n fun e => let (i, j) := (e / cols, e % cols)
          sumUpTo k fun r => (arg A)[i * k + r]! * (arg B)[r * cols + j]!)
      | .matmulNT A B =>
        let (cols, k) := (dims node.shape 1, dims (shape A) 1)
        pure (build n fun e => let (i, j) := (e / cols, e % cols)
          sumUpTo k fun r => (arg A)[i * k + r]! * (arg B)[j * k + r]!)
      | .matmulTN A B =>
        let (rows, cols, k) := (dims node.shape 0, dims node.shape 1, dims (shape A) 0)
        pure (build n fun e => let (i, j) := (e / cols, e % cols)
          sumUpTo k fun r => (arg A)[r * rows + i]! * (arg B)[r * cols + j]!)
      -- Transformer ops, row by row (cols = row length).
      | .silu a => pure (build n fun e => let x := (arg a)[e]!; x * sigma x)
      | .siluBack a g => pure (build n fun e =>
          let x := (arg a)[e]!
          (arg g)[e]! * sigma x * (1 + x * (1 - sigma x)))
      | .rmsnorm a =>
        let (rows, cols) := (dims node.shape 0, dims node.shape 1)
        let x := arg a
        let r := build rows fun i => rms x i cols  -- 1 / √(mean(row²) + ε), per row
        pure (build n fun e => x[e]! * r[e / cols]!)
      | .rmsnormBack a g =>
        -- y = x·r with r = (mean(x²) + ε)^(−1/2); ∂L/∂x = r·g − r³·x·(Σ g·x)/cols
        let (rows, cols) := (dims node.shape 0, dims node.shape 1)
        let (x, gy) := (arg a, arg g)
        let r := build rows fun i => rms x i cols
        let dot := build rows fun i => sumUpTo cols fun j => gy[i * cols + j]! * x[i * cols + j]!
        pure (build n fun e =>
          let i := e / cols
          r[i]! * gy[e]! - r[i]! * r[i]! * r[i]! * x[e]! * dot[i]! / cols.toFloat)
      | .causalSoftmax a =>
        -- Row i keeps columns j ≤ i (a token sees itself and the past only).
        -- Subtracting the row's max before exp keeps exp from overflowing.
        let (rows, cols) := (dims node.shape 0, dims node.shape 1)
        let x := arg a
        let hi (i : Nat) := min (i + 1) cols  -- columns 0 .. hi-1 are visible
        let mx := build rows fun i => (List.range (hi i)).foldl (fun m j => max m x[i * cols + j]!) (-1 / 0)
        let total := build rows fun i => sumUpTo (hi i) fun j => Float.exp (x[i * cols + j]! - mx[i]!)
        pure (build n fun e =>
          let (i, j) := (e / cols, e % cols)
          if j ≤ i then Float.exp (x[e]! - mx[i]!) / total[i]! else 0)
      | .softmaxBack s g =>
        let (rows, cols) := (dims node.shape 0, dims node.shape 1)
        let (y, gy) := (arg s, arg g)
        let dot := build rows fun i => sumUpTo cols fun j => gy[i * cols + j]! * y[i * cols + j]!
        pure (build n fun e => y[e]! * (gy[e]! - dot[e / cols]!))
      | .rope c a =>
        -- Pair (2p, 2p+1) of row t turns by angle c · t · base^(−2p/cols).
        let cols := dims node.shape 1
        let x := arg a
        pure (build n fun e =>
          let (t, j) := (e / cols, e % cols)
          let p := j / 2
          let angle := c * t.toFloat * Float.pow ropeBase (-(2 * p).toFloat / cols.toFloat)
          let (x0, x1) := (x[t * cols + 2 * p]!, x[t * cols + 2 * p + 1]!)
          if j % 2 == 0 then x0 * Float.cos angle - x1 * Float.sin angle
          else x0 * Float.sin angle + x1 * Float.cos angle)
      | .embed E ids =>
        let d := dims node.shape 1
        pure (build n fun e => (arg E)[token (arg ids) (e / d) * d + e % d]!)
      | .embedBack ids g =>
        let d := dims node.shape 1
        let tokens := (arg ids).size
        pure (build n fun e => sumUpTo tokens fun t =>
          if token (arg ids) t == e / d then (arg g)[t * d + e % d]! else 0)
      | .crossEntropy logits ids =>
        let cols := dims (shape logits) 1
        pure (build n fun t =>
          logSumExp (arg logits) t cols - (arg logits)[t * cols + token (arg ids) t]!)
      | .crossEntropyBack logits ids g =>
        let (rows, cols) := (dims node.shape 0, dims node.shape 1)
        let l := arg logits
        let lse := build rows fun t => logSumExp l t cols
        pure (build n fun e =>
          let (t, v) := (e / cols, e % cols)
          let p := Float.exp (l[e]! - lse[t]!)
          (p - (if v == token (arg ids) t then 1 else 0)) * (arg g)[t]!)
    vals := vals.push out
  return vals

end Cpu

end LeanGrad

end
