import LeanGrad

-- Chapters 5 and 6 (docs/): every op's gradient against central differences
-- (CPU, f64), then every op on the GPU against the CPU. It doubles as the
-- exercise checker: give `opTape` a case for a new op and it gets both checks.
-- Python twin: python/tests/test_engine.py.
--
--     lake exe check [--backend=vulkan|kompute] [--device=N]     (inside nix-shell)

open LeanGrad

def ops : List String :=
  ["add", "sub", "mul", "scale", "sigmoid", "matvec", "matTvec", "outer", "sum", "expand",
   "matmul", "matmulNT", "matmulTN", "silu", "rmsnorm", "causalSoftmax", "rope", "embed",
   "crossEntropy"]

structure OpTape where
  tape : Tape
  loss : Var
  params : Array Var
  grads : Array Var
  env : Env

/-- A small tape whose loss reaches every parameter through `op`, plus values
for its leaves. The loss weights the op's output by a fixed random tensor `r`,
so no gradient vanishes by symmetry. -/
def opTape (op : String) : Except String OpTape := do
  let build : Trace (Var × Array Var × Array Var) := do
    let A ← param "A" [5, 3]
    let B ← param "B" [5, 3]
    let u ← param "u" [5]
    let v ← param "v" [3]
    let s ← param "s" []
    let M ← param "M" [3, 4]
    let N ← param "N" [4, 3]
    let Q ← param "Q" [4, 4]   -- square, for the causal softmax
    let R ← param "R" [5, 4]   -- an even number of columns, for rope
    let E ← param "E" [6, 3]   -- an embedding table: 6 tokens, vectors of 3
    let ids ← input "ids" [5]  -- token ids (whole numbers): data, never differentiated
    let (out, params) ← match op with
      | "add" => pure (← add A B, #[A, B])
      | "sub" => pure (← sub A B, #[A, B])
      | "mul" => pure (← mul A B, #[A, B])
      | "scale" => pure (← scale (-1.5) A, #[A])
      | "sigmoid" => pure (← sigmoid A, #[A])
      | "matvec" => pure (← matvec A v, #[A, v])
      | "matTvec" => pure (← matTvec A u, #[A, u])
      | "outer" => pure (← outer u v, #[u, v])
      | "sum" => pure (← sum A, #[A])
      | "expand" => pure (← expand s [5, 3], #[s])
      | "matmul" => pure (← matmul A M, #[A, M])
      | "matmulNT" => pure (← matmulNT A N, #[A, N])
      | "matmulTN" => pure (← matmulTN A B, #[A, B])
      | "silu" => pure (← silu A, #[A])
      | "rmsnorm" => pure (← rmsnorm A, #[A])
      | "causalSoftmax" => pure (← causalSoftmax Q, #[Q])
      | "rope" => pure (← rope 1 R, #[R])
      | "embed" => pure (← embed E ids, #[E])
      | "crossEntropy" => pure (← crossEntropy (← matmul A M) ids, #[A, M])
      | _ => throw s!"no test tape for op {op}"
    let r ← input "r" (← shapeOf out)
    let loss ← sum (← mul out r)
    return (loss, params, ← grad loss params)
  let ((loss, params, grads), tape) ← build.run #[]
  let rSize := match tape.find? (·.op matches .input "r") with
    | some node => node.shape.numel
    | none => 0
  let env := [("A", uniforms 1 15), ("B", uniforms 2 15), ("u", uniforms 3 5), ("v", uniforms 4 3),
    ("s", uniforms 5 1), ("r", uniforms 6 rSize), ("M", uniforms 7 12), ("N", uniforms 8 12),
    ("Q", uniforms 9 16), ("R", uniforms 10 20), ("E", uniforms 11 18),
    ("ids", ⟨#[1, 3, 0, 2, 1]⟩)]  -- valid rows of E (6) and of the logits' 4 columns
  return { tape, loss, params, grads, env }

/-- The whole transformer's gradients against central differences, on a model
small enough for that (chapter 20): every parameter entry, two forward passes each. -/
def transformerCheck : Except String Float := do
  let c : Transformer.Config := { vocab := 7, dim := 8, heads := 2, layers := 1, hidden := 8 }
  let build : Trace (Var × Array (String × Var) × Array Var) := do
    let (_, loss, params) ← Transformer.build c 6
    return (loss, params, ← grad loss (params.map (·.2)))
  let ((loss, params, grads), tape) ← build.run #[]
  let mut env : Env := [("ids", ⟨#[1, 4, 0, 6, 2, 3]⟩), ("targets", ⟨#[4, 0, 6, 2, 3, 5]⟩)]
  for h : k in [0:params.size] do
    let (name, v) := params[k]
    env := (name, uniforms (100 + k.toUInt64) tape[v]!.shape.numel 0.5) :: env
  let vals ← Cpu.run tape env
  let mut worst := 0
  for ((name, _), g) in params.zip grads do
    worst := max worst (maxRelErr vals[g]! (← numericGrad tape loss env name))
  return worst

def nameOf (tape : Tape) (v : Var) : String :=
  match tape[v]!.op with
  | .param n | .input n => n
  | _ => s!"%{v}"

def main (args : List String) : IO UInt32 := do
  let mut backendName := "vulkan"
  let mut device := 0
  for arg in args do
    match arg.splitOn "=" with
    | ["--backend", b] => backendName := b
    | ["--device", d] => device := d.toNat!
    | _ => throw (IO.userError "usage: check [--backend=vulkan|kompute] [--device=N]")
  let mut ok := true

  IO.println "gradients vs central differences (CPU, f64), max rel err:"
  for op in ops do
    let t ← IO.ofExcept (opTape op)
    let vals ← IO.ofExcept (Cpu.run t.tape t.env)
    let mut line := s!"  {op}:"
    for (p, g) in t.params.zip t.grads do
      let numeric ← IO.ofExcept (numericGrad t.tape t.loss t.env (nameOf t.tape p))
      let err := maxRelErr vals[g]! numeric
      ok := ok && err < 1e-7
      line := line ++ s!" d/d{nameOf t.tape p} {sci err}"
    IO.println line

  let err ← IO.ofExcept transformerCheck
  ok := ok && err < 1e-7
  IO.println s!"  the whole transformer (tiny: d = 8, 1 block, 6 tokens): {sci err}"

  let backend ← match backendName with
    | "vulkan" => Vulkan.backend device
    | "kompute" => Kompute.backend device
    | other => throw (IO.userError s!"unknown backend {other}")
  IO.println s!"\nGPU f32 vs CPU f64, max rel err ({backend.name} on {backend.device}):"
  for op in ops do
    let t ← IO.ofExcept (opTape op)
    let vals ← IO.ofExcept (Cpu.run t.tape t.env)
    let outputs := #[t.loss] ++ t.grads
    let gpu ← Gpu.compile backend t.tape outputs
    gpu.write t.env
    let got ← gpu.run
    let err := (outputs.zip got).foldl (fun e (v, x) => max e (maxRelErr x vals[v]!)) 0
    ok := ok && err < 1e-5
    IO.println s!"  {op}: {sci err}"
  IO.println (if ok then "\nall checks passed" else "\nCHECK FAILED")
  return if ok then 0 else 1
