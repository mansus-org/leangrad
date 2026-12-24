module

public import LeanGrad.Cpu

-- Chapter 6 (docs/06-floating-point-and-checking.md): gradient checking.
--
-- WHY
--
-- `grad` (LeanGrad/Autodiff.lean) is clever, and clever code has bugs. A
-- derivative can be checked against its definition without any cleverness:
--
--     ∂L/∂x_k  is the limit of  (L(x + h·e_k) − L(x)) / h  as h → 0
--
-- where e_k is the vector with 1 at position k and 0 elsewhere ("nudge entry
-- k alone"). We can't take a limit on a computer, but a small h comes close.
-- The symmetric version, "central differences", is much more accurate:
--
--     ∂L/∂x_k ≈ (L(x + h·e_k) − L(x − h·e_k)) / 2h      (error O(h²))
--
-- The error terms proportional to h cancel between the two sides, leaving
-- terms in h². With h = 1e-5 that is about 1e-10. Rounding adds about
-- 1e-16 / h ≈ 1e-11, so analytic and numeric gradients should agree to
-- roughly 1e-10 to 1e-12 in float64, which is what we see.
--
-- It costs two forward passes per parameter entry, so it is only usable on
-- small problems. That is fine: a gradient bug shows up at any size.
--
-- This file also holds small helpers the checks share: deterministic test
-- data (`uniforms`), short number printing (`sci`), and the error metric
-- (`maxRelErr`). Python twin: python/src/leangrad/gradcheck.py.

public section

namespace LeanGrad

/-- Central-difference estimate of ∂loss/∂x for every entry x of the leaf
`name`. Runs only the forward part of the tape (the nodes up to `loss`), so
it checks `grad` against the definition of the derivative, not against
itself. -/
def numericGrad (tape : Tape) (loss : Var) (env : Env) (name : String) (h : Float := 1e-5) :
    Except String FloatArray := do
  let forward := tape.extract 0 (loss + 1)  -- drop any backward nodes after the loss
  let some x := env.lookup name | throw s!"no value for {name}"
  -- The loss with leaf `name` replaced by x'. `List.lookup` returns the first
  -- match, so putting the new entry in front shadows the original one.
  let lossAt (x' : FloatArray) : Except String Float := do
    let vals ← Cpu.run forward ((name, x') :: env)
    pure vals[loss]![0]!
  let mut g := FloatArray.emptyWithCapacity x.size
  for k in [0:x.size] do
    let up ← lossAt (x.set! k (x[k]! + h))    -- L(x + h·e_k)
    let down ← lossAt (x.set! k (x[k]! - h))  -- L(x − h·e_k)
    g := g.push ((up - down) / (2 * h))
  return g

/-- Deterministic uniform samples in [-scale, scale), from a 64-bit LCG: test
data that comes out the same in Lean and Python (leangrad.gradcheck.uniforms).

An LCG ("linear congruential generator") is the simplest random number
generator: s ← s · a + c, wrapping around at 2⁶⁴ (UInt64 arithmetic wraps
automatically). The top 53 bits of s, divided by 2⁵³, give a float in [0, 1).
It is not good randomness, but it is reproducible everywhere, which is what
tests need. The constants are Knuth's MMIX ones. -/
def uniforms (seed : UInt64) (count : Nat) (scale : Float := 1) : FloatArray := Id.run do
  let mut s := seed
  let mut out := FloatArray.emptyWithCapacity count
  for _ in [0:count] do
    s := s * 6364136223846793005 + 1442695040888963407
    out := out.push (scale * ((s >>> 11).toFloat / 9007199254740992.0 * 2 - 1))
  return out

/-- `x` with three significant digits, e.g. `3.14e-7` (`toString` shows six
decimals, which prints every small error as 0.000000). -/
def sci (x : Float) : String := Id.run do
  if x == 0 || x.isNaN || x.isInf then return toString x
  -- x = d.dd × 10^e: find e, then the three digits d dd.
  let mut e := (Float.log10 x.abs).floor
  let mut digits := (x.abs / Float.pow 10 e * 100).round.toUInt64.toNat
  if digits ≥ 1000 then  -- rounding carried over, e.g. 9.996 → 10.0
    digits := digits / 10
    e := e + 1
  let frac := toString (digits % 100)
  let frac := if frac.length < 2 then "0" ++ frac else frac
  let sign := if x < 0 then "-" else ""
  let expo := if e < 0 then s!"-{(-e).toUInt64}" else s!"{e.toUInt64}"
  return s!"{sign}{digits / 100}.{frac}e{expo}"

/-- Largest entrywise error, relative to the larger magnitude (absolute below 1):
max over k of |a_k − b_k| / max(1, |a_k|, |b_k|).

Why this formula: a pure relative error |a − b| / |b| explodes when b is near
0 (gradients often are), and a pure absolute error |a − b| is meaningless for
large values. Dividing by max(1, ...) gives relative error for big numbers and
absolute error for small ones. Arrays of different sizes get infinity. -/
def maxRelErr (a b : FloatArray) : Float := Id.run do
  if a.size != b.size then return 1 / 0
  let mut worst := 0
  for k in [0:a.size] do
    let size := max 1 (max a[k]!.abs b[k]!.abs)
    worst := max worst ((a[k]! - b[k]!).abs / size)
  return worst

end LeanGrad

end
