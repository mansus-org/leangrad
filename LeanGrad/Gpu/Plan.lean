module

public import LeanGrad.Tape
public import LeanGrad.Gpu.Fusion

-- Chapter 13 (docs/13-from-tape-to-gpu-work.md): turning a tape into GPU work.
--
-- WHAT A GPU NEEDS TO HEAR
--
-- A GPU doesn't run a tape. It runs *kernels* (small programs, in
-- gpu/kernels/) over *buffers* (arrays in GPU memory). So this file answers
-- one question: which buffers, and which kernel launches ("dispatches"), in
-- which order? The answer is a `Plan`:
--
--   sizes        one float32 buffer per tape node (node i ↔ buffer i), plus
--                scratch buffers some kernels need for partial results
--   dispatches   kernel launches: kernel name, buffers (output first), small
--                arguments (push constants), number of workgroups
--
-- `Plan.ofTape` builds it in four steps:
--   1. fusion        Fusion.find picks regions to run as one `rowfused` pass
--   2. lowering      every other node becomes one or two dispatches (lowerNode)
--   3. pruning       dispatches no requested output needs are dropped (prune)
--   4. scheduling    dispatches are sorted by dependency level (byLevel), so
--                    the runtime needs one barrier per level, no more
--
-- This file only plans; LeanGrad/Gpu/Backend.lean hands the plan to a GPU
-- API. Python twin: python/src/leangrad/gpu/plan.py.

public section

namespace LeanGrad.Gpu

/-- One kernel launch.

* `kernel`: its name (a file in gpu/kernels/, see `kernels` in lakefile.lean)
* `buffers`: buffer indices, bound to the kernel's bindings 0, 1, 2, ...;
  binding 0 (the first) is the one it writes
* `push`: four 32-bit push constants `[m, n, k, u]`, whose meaning each
  kernel's header explains (a float travels as its bits)
* `groups`: how many workgroups to launch
* `spec`: specialization constants, fixed when the backend compiles the
  kernel (`rowfused` receives its row program this way) -/
structure Dispatch where
  kernel : String
  buffers : Array Nat
  push : Array UInt32
  groups : Nat
  spec : Array UInt32 := #[]
  deriving Repr, Inhabited

/-- A tape lowered for the GPU. Buffer `i` holds node `i` for `i < tape.size`
(size 0 for nodes that live in a fused kernel's registers); the buffers after
those are scratch. -/
structure Plan where
  sizes : Array Nat
  dispatches : Array Dispatch
  groups : Array Fusion.Group

structure Options where
  /-- Run matvec … matTvec regions as one pass (Fusion.lean). -/
  fuse : Bool := true
  /-- The subgroup size kernels run with on the device (see
  `probeSubgroupSize` in Backend.lean). Decides which rows fit in registers. -/
  subgroupSize : Nat := 32

/-- Threads per workgroup of the element-wise kernels (and the unit `segsum`
and `mattvec_partial` count columns in). -/
def groupSize : Nat := 64

/-- Rows per chunk of `mattvec_partial`: Aᵀy is summed per chunk, then across
chunks (see gpu/kernels/mattvec_partial.comp). -/
def rowsPerChunk : Nat := 512

/-- Subgroups a `rowfused` launch aims for: about as many as the GPU can run
at once (each loops over its share of the rows). On the Radeon 8060S, 448 to
512 give 2.69 ms per perceptron step; fewer leave memory idle (256: 3.31 ms),
more wait for a second round and add partial results (1024: 3.27 ms).
docs/15-fusion.md; measure with python/bench/fusion_slots.py. -/
def fusedSubgroups : Nat := 512

/-- ⌈a / b⌉ for natural numbers: how many groups of b cover a items. -/
private def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- A `segsum` launch: `o[j] = Σ_i a[i * stride + offset + j]` over `rows`
rows, for `j < count` (gpu/kernels/segsum.comp). -/
def segsum (out a rows stride offset count : Nat) : Dispatch :=
  { kernel := "segsum", buffers := #[out, a],
    push := #[rows.toUInt32, stride.toUInt32, offset.toUInt32, count.toUInt32],
    groups := ceilDiv count groupSize }

/-! ## Step 2: lowering, one node at a time -/

/-- The dispatches that compute node `i` on its own; scratch buffers they need
are appended to `sizes`.

Most ops are one dispatch over one thread per output entry. Three need more
thought: `sum` uses one workgroup with a tree reduction, `matvec` one
subgroup per row, and `matTvec` two passes through a scratch buffer of
per-chunk partial sums (each kernel's file explains why). -/
def lowerNode (tape : Tape) (i : Var) (sizes : Array Nat) : Array Nat × Array Dispatch :=
  let n := tape[i]!.shape.numel
  let numel (v : Var) := tape[v]!.shape.numel
  let dim (v : Var) (k : Nat) := tape[v]!.shape.getD k 0  -- dimension k of node v's shape
  -- A matrix product C = op(A, B) with C : [m, n] and inner dimension k: one
  -- workgroup per 64 × 64 tile of C (gpu/kernels/gemm.comp).
  let gemm (kernel : String) (A B k : Nat) : Dispatch :=
    let (m, cols) := (dim i 0, dim i 1)
    { kernel, buffers := #[i, A, B], push := #[m.toUInt32, cols.toUInt32, k.toUInt32, 0],
      groups := ceilDiv m 64 * ceilDiv cols 64 }
  -- A row-wise kernel over a [rows, cols] matrix: one workgroup per row (rows.glsl).
  let rowwise (kernel : String) (args : List Var) (rows cols : Nat) : Dispatch :=
    { kernel, buffers := (i :: args).toArray, push := #[rows.toUInt32, cols.toUInt32, 0, 0],
      groups := rows }
  -- An element-wise dispatch: output i, inputs `args`, pc.n = n, C = c.
  let each (kernel : String) (args : List Var) (c : Float := 0) : Dispatch :=
    { kernel, buffers := (i :: args).toArray, push := #[0, n.toUInt32, 0, c.toFloat32.toBits],
      groups := ceilDiv n groupSize }
  match tape[i]!.op with
  | .input _ | .param _ => (sizes, #[])  -- written by the host, not by a kernel
  | .fill c => (sizes, #[each "fill" [] c])
  | .add a b => (sizes, #[each "add" [a, b]])
  | .sub a b => (sizes, #[each "sub" [a, b]])
  | .mul a b => (sizes, #[each "mul" [a, b]])
  | .scale c a => (sizes, #[each "scale" [a] c])
  | .sigmoid a => (sizes, #[each "sigmoid" [a]])
  | .sigmoidBack s g => (sizes, #[each "sigmoid_back" [s, g]])
  | .expand a => (sizes, #[each "expand" [a]])
  | .sum a =>
    (sizes, #[{ kernel := "sum", buffers := #[i, a], push := #[0, (numel a).toUInt32, 0, 0],
                groups := 1 }])
  | .matvec A x =>
    -- one subgroup per row, grid-strided: a few rows per workgroup is plenty
    (sizes, #[{ kernel := "matvec", buffers := #[i, A, x],
                push := #[n.toUInt32, (numel x).toUInt32, 0, 0], groups := min 65535 (ceilDiv n 4) }])
  | .matTvec A y =>
    let (m, k) := (numel y, n)  -- A is m × k
    let chunks := ceilDiv m rowsPerChunk
    let scratch := sizes.size   -- a new buffer: chunks × k partial sums
    (sizes.push (chunks * k),
     #[{ kernel := "mattvec_partial", buffers := #[scratch, A, y],
         push := #[m.toUInt32, k.toUInt32, rowsPerChunk.toUInt32, 0],
         groups := chunks * ceilDiv k groupSize },
       segsum i scratch chunks k 0 k])
  | .outer u v =>
    (sizes, #[{ kernel := "outer", buffers := #[i, u, v],
                push := #[(numel u).toUInt32, (numel v).toUInt32, 0, 0], groups := ceilDiv n groupSize }])
  -- Matrix products: the inner dimension is A's columns (A's rows for Aᵀ·B).
  | .matmul A B => (sizes, #[gemm "matmul" A B (dim A 1)])
  | .matmulNT A B => (sizes, #[gemm "matmul_nt" A B (dim A 1)])
  | .matmulTN A B => (sizes, #[gemm "matmul_tn" A B (dim A 0)])
  -- Transformer ops.
  | .silu a => (sizes, #[each "silu" [a]])
  | .siluBack a g => (sizes, #[each "silu_back" [a, g]])
  | .rmsnorm a => (sizes, #[rowwise "rmsnorm" [a] (dim i 0) (dim i 1)])
  | .rmsnormBack a g => (sizes, #[rowwise "rmsnorm_back" [a, g] (dim i 0) (dim i 1)])
  | .causalSoftmax a => (sizes, #[rowwise "causal_softmax" [a] (dim i 0) (dim i 1)])
  | .softmaxBack s g => (sizes, #[rowwise "softmax_back" [s, g] (dim i 0) (dim i 1)])
  | .rope c a =>  -- one thread per column pair; C = the direction of rotation
    (sizes, #[{ kernel := "rope", buffers := #[i, a],
                push := #[(dim i 0).toUInt32, (dim i 1).toUInt32, 0, c.toFloat32.toBits],
                groups := ceilDiv (n / 2) groupSize }])
  | .embed E ids =>  -- one thread per output entry
    (sizes, #[{ kernel := "embed", buffers := #[i, E, ids],
                push := #[(dim i 0).toUInt32, (dim i 1).toUInt32, 0, 0], groups := ceilDiv n groupSize }])
  | .embedBack ids g =>  -- one thread per table entry, looping over the tokens
    (sizes, #[{ kernel := "embed_back", buffers := #[i, ids, g],
                push := #[(dim i 0).toUInt32, (dim i 1).toUInt32, (numel ids).toUInt32, 0],
                groups := ceilDiv n groupSize }])
  | .crossEntropy logits ids =>
    (sizes, #[rowwise "cross_entropy" [logits, ids] (dim logits 0) (dim logits 1)])
  | .crossEntropyBack logits ids g =>
    (sizes, #[rowwise "cross_entropy_back" [logits, ids, g] (dim i 0) (dim i 1)])

/-- One `rowfused` pass for a fused group, then a `segsum` per result.
`rowfused` writes each subgroup's partial results to its own slot of a
scratch buffer, `[Aᵀg (cols values), sum 0, sum 1, ...]`, which is appended
to `sizes`; the segsums add the slots up into the result nodes' buffers. -/
def lowerGroup (g : Fusion.Group) (subgroupSize : Nat) (sizes : Array Nat) :
    Array Nat × Array Dispatch := Id.run do
  let perGroup := max 1 (groupSize / subgroupSize)  -- subgroups per 64-thread workgroup
  let workgroups := max 1 (min (ceilDiv g.rows perGroup) (fusedSubgroups / perGroup))
  let slots := workgroups * perGroup                  -- one per subgroup launched
  let stride := g.cols + g.sums.size                  -- floats per slot
  let partials := sizes.size
  -- Unused load slots still need a buffer bound to them: any input will do.
  let loads := g.loads ++ Array.replicate (Fusion.maxLoads - g.loads.size) g.matrix
  let mut ds : Array Dispatch :=
    #[{ kernel := "rowfused", buffers := #[partials, g.matrix, g.vector] ++ loads,
        push := #[g.rows.toUInt32, g.cols.toUInt32, 0, 0], groups := workgroups,
        spec := g.specialization }]
  for h : q in [0:g.sums.size] do
    ds := ds.push (segsum g.sums[q] partials slots stride (g.cols + q) 1)
  if let some t := g.matTvec then
    ds := ds.push (segsum t partials slots stride 0 g.cols)
  return (sizes.push (slots * stride), ds)

/-! ## Steps 3 and 4: pruning and scheduling

Every buffer is written by exactly one dispatch (the tape is SSA, and so is
the plan). That makes both steps simple: "who computes buffer b?" has one
answer, `writers`. -/

/-- For each buffer, the dispatch that writes it (`none`: the host does). -/
private def writers (buffers : Nat) (ds : Array Dispatch) : Array (Option Nat) := Id.run do
  let mut w := Array.replicate buffers none
  for h : k in [0:ds.size] do
    w := w.set! ds[k].buffers[0]! (some k)
  return w

/-- Only the dispatches that some output depends on. Walks backwards from the
outputs through the writers of every buffer read, like a garbage collector
marking what is reachable. -/
def prune (buffers : Nat) (outputs : Array Nat) (ds : Array Dispatch) : Array Dispatch := Id.run do
  let writer := writers buffers ds
  let mut keep := Array.replicate ds.size false
  let mut seen := Array.replicate buffers false
  let mut todo := outputs  -- buffers whose writer we still have to keep
  while !todo.isEmpty do
    let b := todo.back!
    todo := todo.pop
    if seen[b]! then continue
    seen := seen.set! b true
    if let some k := writer[b]! then
      keep := keep.set! k true
      todo := todo ++ ds[k]!.buffers.extract 1 ds[k]!.buffers.size  -- its inputs
  return (Array.range ds.size).filterMap fun k => if keep[k]! then some ds[k]! else none

/-- Sort dispatches by dependency level: level 0 reads only what the host
wrote, level k + 1 reads something level k wrote. Dispatches on one level
never depend on each other, so the backends need barriers only between
levels.

Levels are found by relaxation: start every dispatch at level 0 and keep
raising each to one above its deepest input's writer until nothing changes.
(Simpler than a topological sort, and the plans are small.) -/
def byLevel (buffers : Nat) (ds : Array Dispatch) : Array Dispatch := Id.run do
  let writer := writers buffers ds
  let mut level := Array.replicate ds.size 0
  for _ in [0:ds.size] do  -- relax until stable: one round per level at most
    let mut changed := false
    for h : k in [0:ds.size] do
      let mut l := 0
      for b in ds[k].buffers.extract 1 ds[k].buffers.size do
        if let some w := writer[b]! then
          if w != k then l := max l (level[w]! + 1)
      if l != level[k]! then
        level := level.set! k l
        changed := true
    unless changed do break
  -- Bucket by level, keeping the original order inside each level.
  let mut levels : Array (Array Dispatch) := #[]
  for h : k in [0:ds.size] do
    while levels.size ≤ level[k]! do
      levels := levels.push #[]
    levels := levels.modify level[k]! (·.push ds[k])
  return levels.flatten

/-! ## All four steps -/

/-- Lower `tape` to a plan that computes `outputs`. -/
def Plan.ofTape (tape : Tape) (outputs : Array Var) (opts : Options := {}) : Plan := Id.run do
  -- 1. Fusion: which nodes a fused pass takes over.
  let groups := if opts.fuse then Fusion.find tape outputs opts.subgroupSize else #[]
  let mut inRegisters := Array.replicate tape.size false  -- members: no buffer needed
  let mut byGroup := Array.replicate tape.size false      -- members and results: no own dispatch
  for g in groups do
    for v in g.members do
      inRegisters := inRegisters.set! v true
    for v in g.members ++ g.sums ++ g.matTvec.toArray do
      byGroup := byGroup.set! v true
  let mut sizes := (Array.range tape.size).map fun v =>
    if inRegisters[v]! then 0 else tape[v]!.shape.numel
  -- 2. Lowering: every other node on its own, then each fused group.
  let mut dispatches := #[]
  for i in [0:tape.size] do
    unless byGroup[i]! do
      let (s, ds) := lowerNode tape i sizes
      sizes := s
      dispatches := dispatches ++ ds
  for g in groups do
    let (s, ds) := lowerGroup g opts.subgroupSize sizes
    sizes := s
    dispatches := dispatches ++ ds
  -- 3 and 4. Pruning, then scheduling.
  return { sizes, groups,
           dispatches := byLevel sizes.size (prune sizes.size outputs dispatches) }

end LeanGrad.Gpu

end
