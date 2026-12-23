import LeanGrad

-- Chapters 4 to 15 (docs/), end to end: an n-input perceptron (one sigmoid
-- neuron) over a batch of B samples, trained with mean squared error:
--
--     L = mean((σ(X·w + b) − y)²)        X : [B, n]  y : [B]  w : [n]  b : []
--
-- 1. trace the forward pass, then append its backward pass with `grad`
-- 2. check the backward pass against central differences (CPU, f64)
-- 3. run the same tape on the GPU (f32), directly on Vulkan or through
--    Kompute (--backend), and compare it with the CPU. By default the GPU plan
--    fuses the matvec, everything row-local after it and the backward Xᵀg
--    into one pass over X (LeanGrad/Gpu/Fusion.lean); --fuse=off runs every node
--    as its own kernel.
-- 4. train on the GPU, replaying the recorded command buffer every step

open LeanGrad

/-- One sigmoid neuron over a batch, with mean-squared-error loss.
Returns the loss and the parameters to differentiate. -/
def perceptron (B n : Nat) : Trace (Var × Array Var) := do
  let X ← input "X" [B, n]
  let y ← input "y" [B]
  let w ← param "w" [n]
  let b ← param "b" []
  let z ← add (← matvec X w) (← expand b [B])  -- z = X·w + b
  let d ← sub (← sigmoid z) y                   -- d = σ(z) − y
  let loss ← scale (1 / B.toFloat) (← sum (← mul d d))
  return (loss, #[w, b])

/-- Targets produced by a "teacher" perceptron, so training has an exact optimum. -/
def teacher (B n : Nat) (X w : FloatArray) (b : Float) : FloatArray := Id.run do
  let mut y := FloatArray.emptyWithCapacity B
  for i in [0:B] do
    let mut z := b
    for j in [0:n] do
      z := z + X[i * n + j]! * w[j]!
    y := y.push (1 / (1 + Float.exp (-z)))
  return y

def sgdStep (x g : FloatArray) (lr : Float) : FloatArray := Id.run do
  let mut out := x
  for k in [0:x.size] do
    out := out.set! k (x[k]! - lr * g[k]!)
  return out

structure Problem where
  tape : Tape
  loss : Var
  dw : Var
  db : Var
  env : Env
  wTrue : FloatArray

def problem (B n : Nat) : Except String Problem := do
  let ((loss, grads), tape) ← (do
      let (loss, params) ← perceptron B n
      return (loss, ← grad loss params)).run #[]
  let X := uniforms 1 (B * n)
  let wTrue := uniforms 2 n 2
  let env := [("X", X), ("y", teacher B n X wTrue 0.5), ("w", uniforms 3 n 0.1), ("b", ⟨#[0]⟩)]
  return { tape, loss, dw := grads[0]!, db := grads[1]!, env, wTrue }

/-- CPU loss, and the analytic gradients' error against central differences. -/
def cpuCheck (p : Problem) : Except String (Float × Float × Float) := do
  let vals ← Cpu.run p.tape p.env
  let numW ← numericGrad p.tape p.loss p.env "w"
  let numB ← numericGrad p.tape p.loss p.env "b"
  return (vals[p.loss]![0]!, maxRelErr vals[p.dw]! numW, maxRelErr vals[p.db]! numB)

-- ✏️ Change B, n here to check other shapes in the editor (CPU only).
#eval do
  let (loss, errW, errB) ← cpuCheck (← problem 8 3)
  return s!"loss {loss}, max rel err dL/dw {sci errW}, dL/db {sci errB}"

structure Options where
  backend := "vulkan"
  device := 0
  fuse := true
  batch := 256
  features := 16
  steps := 500

def usage : String :=
  "usage: perceptron [--backend=vulkan|kompute] [--device=N] [--fuse=on|off] [--batch=B] \
    [--features=n] [--steps=S]"

def parseOptions (args : List String) : Except String Options :=
  args.foldlM (init := {}) fun o arg => do
    let nat (v : String) : Except String Nat := match v.toNat? with
      | some n => pure n
      | none => throw s!"{arg}: not a number\n{usage}"
    match arg.splitOn "=" with
    | ["--backend", b] => return { o with backend := b }
    | ["--device", v] => return { o with device := (← nat v) }
    | ["--fuse", "on"] => return { o with fuse := true }
    | ["--fuse", "off"] => return { o with fuse := false }
    | ["--batch", v] => return { o with batch := (← nat v) }
    | ["--features", v] => return { o with features := (← nat v) }
    | ["--steps", v] => return { o with steps := (← nat v) }
    | _ => throw s!"unknown argument {arg}\n{usage}"

def main (args : List String) : IO UInt32 := do
  let o ← IO.ofExcept (parseOptions args)
  let small := o.batch * o.features ≤ 100000
  let p ← IO.ofExcept (problem o.batch o.features)
  IO.println s!"tape: {p.tape.size} nodes, the first {p.loss + 1} forward\n{p.tape.pretty}\n"

  let cpu ← IO.ofExcept (Cpu.run p.tape p.env)
  IO.println s!"CPU f64  loss {cpu[p.loss]![0]!}"
  let mut ok := true
  if small then  -- two forward passes per parameter: small problems only
    let numW ← IO.ofExcept (numericGrad p.tape p.loss p.env "w")
    let numB ← IO.ofExcept (numericGrad p.tape p.loss p.env "b")
    let (errW, errB) := (maxRelErr cpu[p.dw]! numW, maxRelErr cpu[p.db]! numB)
    IO.println s!"  vs central differences: dL/dw {sci errW}  dL/db {sci errB}  (max rel err)"
    ok := errW < 1e-6 && errB < 1e-6

  let backend ← match o.backend with
    | "vulkan" => Vulkan.backend o.device
    | "kompute" => Kompute.backend o.device
    | other => throw (IO.userError s!"unknown backend {other}\n{usage}")
  let gpu ← Gpu.compile backend p.tape #[p.loss, p.dw, p.db] (fuse := o.fuse)
  let (dispatches, barriers) ← gpu.program.stats
  IO.println s!"GPU f32  {backend.name} on {backend.device} (subgroups of {backend.subgroupSize}): \
    {gpu.plan.sizes.size} buffers, {dispatches} dispatches, {barriers} barriers"
  for g in gpu.plan.groups do
    IO.println s!"  fused: {g.pretty}"
  gpu.write p.env
  let out ← gpu.run
  let gpuErr := #[maxRelErr out[0]! cpu[p.loss]!, maxRelErr out[1]! cpu[p.dw]!,
    maxRelErr out[2]! cpu[p.db]!]
  IO.println s!"  loss {out[0]![0]!}; vs CPU: loss {sci gpuErr[0]!}  dL/dw {sci gpuErr[1]!}  dL/db {sci gpuErr[2]!}  (max rel err)"
  ok := ok && gpuErr.all (· < 1e-4)

  -- Train: write the parameters, replay the recording, update on the host.
  let lr : Float := 4.0
  let mut w := (p.env.lookup "w").get!
  let mut b := (p.env.lookup "b").get!
  let start ← IO.monoNanosNow
  for step in [0:o.steps] do
    gpu.write [("w", w), ("b", b)]
    let out ← gpu.run
    if step % 100 == 0 then IO.println s!"step {step}: loss {sci out[0]![0]!}"
    w := sgdStep w out[1]! lr
    b := sgdStep b out[2]! lr
  let ms := ((← IO.monoNanosNow) - start).toFloat / 1e6 / o.steps.toFloat
  gpu.write [("w", w), ("b", b)]
  let final ← gpu.run
  IO.println s!"step {o.steps}: loss {sci final[0]![0]!}"
  IO.println s!"{sci ms} ms/step over {o.steps} steps"
  if small then
    IO.println s!"learned b {b[0]!} (teacher 0.5), max |w − w_teacher| {sci (maxRelErr w p.wTrue)}"
  IO.println (if ok then "gradient checks passed" else "GRADIENT CHECK FAILED")
  return if ok then 0 else 1
