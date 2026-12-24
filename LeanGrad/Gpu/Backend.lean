module

public import LeanGrad.Cpu
public import LeanGrad.Gpu.Plan

-- Chapters 11 and 13 (docs/): handing a plan to a GPU API, and running it.
--
-- Plan.lean decides WHAT to run. This file defines the interface every GPU
-- API implements to run it (`Backend`, `Program`), and `compile`, which
-- records a plan once so that each training step only replays it.
--
--   Backend   one GPU, through one API. Two implementations: Vulkan.lean
--             (our own C runtime, gpu/tape_vk.c) and Kompute.lean (a library).
--   Program   one recording in progress: buffers plus the dispatches recorded
--             so far. `run` replays the whole recording.
--   Compiled  a tape recorded on a backend, with helpers to set its inputs by
--             name and read its outputs.
--
-- Interfaces here are plain structures whose fields are functions (records
-- of closures), so each backend fills in its own versions. That is the Lean
-- way to say "interface" or "abstract class".
-- Python twin: python/src/leangrad/gpu/plan.py (`Compiled`, `probe_subgroup_size`).

public section

namespace LeanGrad.Gpu

/-- A recording in progress on some GPU API, with one float32 buffer per plan
entry. Values cross the boundary as `FloatArray` (float64 in Lean); the
backends convert to and from float32. -/
structure Program where
  /-- Record one kernel launch (nothing runs yet). -/
  dispatch : Dispatch → IO Unit
  /-- Stop recording; buffers `outputs` must be readable after every run. -/
  finish : (outputs : Array Nat) → IO Unit
  /-- Set a buffer for the following runs. -/
  write : Nat → FloatArray → IO Unit
  read : Nat → IO FloatArray
  /-- Replay the recording and wait for it. -/
  run : IO Unit
  /-- Dispatches and barriers recorded, for printing. -/
  stats : IO (Nat × Nat)

/-- A GPU API, bound to one device. -/
structure Backend where
  name : String
  device : String
  subgroupSize : Nat
  /-- Buffers of the given sizes. `perRun` buffers (parameters) are rewritten
  before every run; the others (data) are written rarely. Kompute uses the
  difference to decide when to copy; the direct backend doesn't need to. -/
  program : (sizes : Array Nat) → (perRun : Array Nat) → IO Program

/-- The subgroup size this device runs our kernels with: run the `probe`
kernel and read it back. (A driver may run kernels with a size other than
the one it reports as its default; this is the one the kernels see.) Each
backend calls this once when it opens its device. -/
def probeSubgroupSize (program : Array Nat → Array Nat → IO Program) : IO Nat := do
  let p ← program #[1] #[]
  p.dispatch { kernel := "probe", buffers := #[0], push := #[0, 0, 0, 0], groups := 1 }
  p.finish #[0]
  p.run
  return (← p.read 0)[0]!.toUInt64.toNat

/-- A tape recorded on a backend. -/
structure Compiled where
  tape : Tape
  plan : Plan
  program : Program
  outputs : Array Var

/-- Plan `tape` for this backend's device and record it, once. Afterwards
each training step is: `write` the new parameters, `run`. -/
def compile (backend : Backend) (tape : Tape) (outputs : Array Var) (fuse := true) :
    IO Compiled := do
  let plan := Plan.ofTape tape outputs { fuse, subgroupSize := backend.subgroupSize }
  let params := (Array.range tape.size).filter (tape[·]!.op matches .param _)
  let program ← backend.program plan.sizes params
  for d in plan.dispatches do
    program.dispatch d
  program.finish outputs
  return { tape, plan, program, outputs }

/-- Set the leaves named in `env`; the other leaves keep their values. -/
def Compiled.write (c : Compiled) (env : Env) : IO Unit := do
  for h : i in [0:c.tape.size] do
    match c.tape[i].op with
    | .input name | .param name =>
      if let some x := env.lookup name then c.program.write i x
    | _ => pure ()

/-- Replay the recording and read back the outputs, in the order given to `compile`. -/
def Compiled.run (c : Compiled) : IO (Array FloatArray) := do
  c.program.run
  c.outputs.mapM c.program.read

end LeanGrad.Gpu

end
