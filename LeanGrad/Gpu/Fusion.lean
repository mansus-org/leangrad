module

public import LeanGrad.Tape

-- Chapter 15 (docs/15-fusion.md): kernel fusion, one pass over a matrix instead of two.
--
-- THE PROBLEM
--
-- The perceptron's tape reads X twice: forward in `matvec X w`, backward in
-- `matTvec X g`. X is 512 MiB and everything else is tiny, so reading X is
-- the whole cost of a training step, and reading it twice doubles it.
--
-- THE OBSERVATION
--
-- Everything between those two nodes is *row-local*: element-wise ops on
-- [B] vectors, where entry r depends only on entry r of the inputs
-- (z = X·w + b, σ(z), σ(z) − y, ...). So one kernel can take row r of X, do
-- the dot product, run those nodes on single numbers to get g_r, and add
-- g_r·X[r] into Xᵀg while the row is still in registers: X is read once.
--
-- WHAT THIS FILE DOES
--
-- `find` looks for such regions ("groups") on the tape. For each one it
-- compiles the row-local nodes into a *row program*: a few instructions on
-- single numbers, run once per row by the `rowfused` kernel
-- (gpu/kernels/rowfused.comp). The tape itself is not changed: fusion only
-- decides how to run it, so the CPU interpreter remains the reference that
-- checks it.
--
-- A group, anchored at a node `matvec A x` with A : [m, n]:
--   members   nodes computed in registers and never stored: the matvec, then
--             every row-local node of shape [m] that reads a member and reads
--             nothing else that depends on the matvec (so one pass suffices)
--   sums      `sum` of a member: added up over the rows during the pass
--   matTvec   one `matTvec A g` with g a member: accumulated during the pass
--   loads     what members read from outside: [m] vectors (one entry per row)
--             and scalars broadcast with `expand`
-- A group is fused only if no member is needed outside it, because the kernel
-- stores no rows: it writes only the sums and Aᵀg.
--
-- `group?` builds a group in three steps, each its own function below:
--   1. `grow`               which nodes could the pass compute?
--   2. `selfContained`      is any of them needed outside the pass?
--   3. `compileRegion`      turn them into a row program
-- Python twin: python/src/leangrad/gpu/fusion.py.

public section

namespace LeanGrad.Fusion

/-! ## Limits of the `rowfused` kernel (they must match gpu/kernels/rowfused.comp) -/

/-- Row entries per lane (MAXK): a row must fit in one subgroup's registers,
so rows can have at most `entriesPerLane * subgroupSize` entries. -/
def entriesPerLane : Nat := 16
/-- Registers of a row program (MAXREG). -/
def maxRegisters : Nat := 32
/-- Sums per pass (MAXSUMS). -/
def maxSums : Nat := 4
/-- Buffers a row program can load from (bindings 3 to 6). -/
def maxLoads : Nat := 4
/-- Instructions per program (MAXINSTR). -/
def maxInstructions : Nat := 32
/-- Distinct float constants per program (MAXCONST). -/
def maxConstants : Nat := 8

/-! ## Row programs -/

/-- One instruction of a row program. A register holds one float for the
current row; register 0 is the row's dot product z = A[r]·x, which the kernel
computes before running the program. -/
inductive Instr where
  | const (dst : Nat) (c : Float)           -- r[dst] = c
  | row (dst slot : Nat)                    -- r[dst] = load[slot][row]   (e.g. y_r)
  | scalar (dst slot : Nat)                 -- r[dst] = load[slot][0]     (e.g. b)
  | add (dst a b : Nat)                     -- r[dst] = r[a] + r[b]
  | sub (dst a b : Nat)                     -- r[dst] = r[a] − r[b]
  | mul (dst a b : Nat)                     -- r[dst] = r[a] · r[b]
  | scale (dst : Nat) (c : Float) (a : Nat) -- r[dst] = c · r[a]
  | sigmoid (dst a : Nat)                   -- r[dst] = σ(r[a])
  | sigmoidBack (dst s g : Nat)             -- r[dst] = r[g] · r[s] · (1 − r[s])
  | sum (slot a : Nat)                      -- sums[slot] += r[a]
  | weight (a : Nat)                        -- this row's weight in Aᵀg is r[a]
  deriving Repr, Inhabited

instance : ToString Instr where
  toString i := match i with
    | .const d c => s!"r{d} = {c}"
    | .row d s => s!"r{d} = load{s}[row]"
    | .scalar d s => s!"r{d} = load{s}[0]"
    | .add d a b => s!"r{d} = r{a} + r{b}"
    | .sub d a b => s!"r{d} = r{a} - r{b}"
    | .mul d a b => s!"r{d} = r{a} * r{b}"
    | .scale d c a => s!"r{d} = {c} * r{a}"
    | .sigmoid d a => s!"r{d} = sigmoid r{a}"
    | .sigmoidBack d s g => s!"r{d} = r{g} * r{s} * (1 - r{s})"
    | .sum s a => s!"sum{s} += r{a}"
    | .weight a => s!"g = r{a}"

/-- A region of the tape that one `rowfused` pass computes. -/
structure Group where
  /-- The anchor, `matvec matrix vector`: register 0 of the program. -/
  matvec : Var
  matrix : Var
  vector : Var
  rows : Nat
  cols : Nat
  /-- Nodes that live only in registers, in tape order (the matvec first). -/
  members : Array Var
  /-- Buffers the program loads, by slot. -/
  loads : Array Var
  /-- The `sum` nodes the pass produces, by slot. -/
  sums : Array Var
  /-- The `matTvec matrix g` the pass produces, if any. -/
  matTvec : Option Var
  program : Array Instr
  deriving Repr, Inhabited

/-- The distinct float constants of a program, in order of first use. -/
def constants (program : Array Instr) : Array Float :=
  program.foldl (init := #[]) fun cs i => match i with
    | .const _ c | .scale _ c _ => if cs.contains c then cs else cs.push c
    | _ => cs

/-- The program as `rowfused`'s specialization constants (constant_id i is
word i): the instruction count, the sum count, one word per instruction
(`op | dst << 4 | x << 9 | y << 14`, the `OP_*` of rowfused.comp; zero after
the last) and the float constants' bits. Constants are referred to by their
index in `constants program`. -/
def Group.specialization (g : Group) : Array UInt32 :=
  let cs := constants g.program
  let c (x : Float) : Nat := (cs.findIdx? (· == x)).getD 0
  let word (op dst x y : Nat) : UInt32 := (op ||| dst <<< 4 ||| x <<< 9 ||| y <<< 14).toUInt32
  let words := g.program.map fun i => match i with
    | .const d x => word 0 d (c x) 0
    | .row d s => word 1 d s 0
    | .scalar d s => word 2 d s 0
    | .add d a b => word 3 d a b
    | .sub d a b => word 4 d a b
    | .mul d a b => word 5 d a b
    | .scale d x a => word 6 d a (c x)
    | .sigmoid d a => word 7 d a 0
    | .sigmoidBack d s g => word 8 d s g
    | .sum s a => word 9 s a 0
    | .weight a => word 10 0 a 0
  #[g.program.size.toUInt32, g.sums.size.toUInt32] ++ words ++
    Array.replicate (maxInstructions - words.size) 0 ++
    cs.map (·.toFloat32.toBits) ++ Array.replicate (maxConstants - cs.size) 0

/-- Several lines: what the pass computes, its loads, and its program. -/
def Group.pretty (g : Group) : String :=
  let names (vs : Array Var) := ", ".intercalate (vs.toList.map (s!"%{·}"))
  let results := names (g.sums ++ g.matTvec.toArray)
  let loads := (List.range g.loads.size).map fun s => s!"load{s} = %{g.loads[s]!}"
  "\n".intercalate <|
    s!"one pass over %{g.matrix} ({g.rows} x {g.cols}) computes {results}; \
      {g.members.size} nodes stay in registers ({names g.members})" ::
    s!"  {", ".intercalate loads}" ::
    s!"  r0 = %{g.matrix}[row] · %{g.vector}" :: g.program.toList.map (s!"  {·}")

/-! ## Finding groups -/

/-- `users[v]`: the nodes that read v (the tape's edges, reversed). -/
def users (tape : Tape) : Array (Array Var) := Id.run do
  let mut us : Array (Array Var) := Array.replicate tape.size #[]
  for h : i in [0:tape.size] do
    for a in tape[i].op.args do
      us := us.modify a (·.push i)
  return us

/-- Element-wise ops: entry r of the result depends only on entry r of the arguments. -/
def rowLocal : Op → Bool
  | .add .. | .sub .. | .mul .. | .scale .. | .sigmoid _ | .sigmoidBack .. => true
  | _ => false

/-- The nodes one pass around an anchor could compute (step 1's result). -/
structure Region where
  /-- `member[v]`: node v would be computed in registers. -/
  member : Array Bool
  /-- `sum` nodes of members: the pass adds them up over the rows. -/
  sums : Array Var
  /-- A `matTvec A g` with g a member: the pass accumulates it. -/
  matTvec : Option Var

/-- Is node `v` a result the pass writes out (a sum or the matTvec)? -/
def Region.produces (r : Region) (v : Var) : Bool :=
  r.sums.contains v || r.matTvec == some v

/-- Step 1: grow the region forward from the anchor `matvec A x` (node
`anchor`, A with `rows` rows). One sweep over the later nodes, in tape order:

* `dep[v]`: v reads the matvec's result, directly or through other nodes.
  Only such nodes can belong to the region.
* A row-local node of shape [rows] joins as a member if each argument is a
  member or doesn't depend on the matvec at all (data like y, or a scalar
  like b). An argument that depends on the matvec but isn't a member (say,
  the total loss) would need a finished pass, so such nodes can't join.
* A `sum` of a member, and one `matTvec A g` of a member, are the pass's
  results.

Nodes `claimed` by an earlier group are left alone. -/
def grow (tape : Tape) (claimed : Array Bool) (anchor A rows : Nat) : Region := Id.run do
  let mut dep := (Array.replicate tape.size false).set! anchor true
  let mut member := dep
  let mut sums : Array Var := #[]
  let mut matTvec : Option Var := none
  for i in [anchor + 1:tape.size] do
    let node := tape[i]!
    unless node.op.args.any (dep[·]!) do continue
    dep := dep.set! i true
    if claimed[i]! then continue
    match node.op with
    | .sum a => if member[a]! then sums := sums.push i
    | .matTvec M g => if M == A && member[g]! && matTvec.isNone then matTvec := some i
    | op =>
      if rowLocal op && node.shape == [rows] && op.args.all (fun a => member[a]! || !dep[a]!) then
        member := member.set! i true
  return { member, sums, matTvec }

/-- Step 2: the kernel stores no rows, so every member must be used only by
other members or by the pass's results, and must not be a requested output. -/
def Region.selfContained (r : Region) (tape : Tape) (users : Array (Array Var))
    (outputs : Array Var) : Bool :=
  (List.range tape.size).all fun v =>
    !r.member[v]! || (!outputs.contains v && users[v]!.all fun u => r.member[u]! || r.produces u)

/-- The slot of buffer `v` among `loads`, adding it if new. -/
private def slotOf (loads : Array Var) (v : Var) : Nat × Array Var :=
  match loads.findIdx? (· == v) with
  | some s => (s, loads)
  | none => (loads.size, loads.push v)

/-- A region compiled to a row program (step 3's result). -/
structure RowProgram where
  instrs : Array Instr
  /-- Buffers the program reads, by slot. -/
  loads : Array Var
  /-- Broadcasts and constants folded into the program: they need no buffer. -/
  inlined : Array Var
  /-- Registers used (register 0 is the dot product). -/
  registers : Nat

/-- Step 3: compile the region into a row program, in tape order. Each member
gets the next free register. An argument from outside the region is loaded
into a register the first time a member reads it: a `[rows]` vector entry by
entry (`row`), a broadcast scalar from entry 0 (`scalar`), a constant inline
(`const`). Broadcasts and constants only members read need no buffer at all
(`inlined`). -/
def compileRegion (tape : Tape) (users : Array (Array Var)) (outputs : Array Var)
    (anchor : Var) (r : Region) : RowProgram := Id.run do
  let mut reg : Array (Option Nat) := (Array.replicate tape.size none).set! anchor (some 0)
  let mut next := 1  -- the next free register
  let mut loads : Array Var := #[]
  let mut inlined : Array Var := #[]
  let mut program : Array Instr := #[]
  for i in [anchor + 1:tape.size] do
    unless r.member[i]! || r.produces i do continue
    let op := tape[i]!.op
    let args : List Var := match op with
      | .matTvec _ g => [g]  -- the matrix is the kernel's own input
      | _ => op.args
    -- Arguments from outside the pass are loaded into a register once per row.
    for a in args do
      if reg[a]!.isSome then continue
      let inline := !outputs.contains a && users[a]!.all (r.member[·]!)
      match tape[a]!.op, inline with
      | .fill c, true =>
        program := program.push (.const next c)
        inlined := inlined.push a
      | .expand s, true =>
        let (slot, l) := slotOf loads s
        loads := l
        program := program.push (.scalar next slot)
        inlined := inlined.push a
      | _, _ =>
        let (slot, l) := slotOf loads a
        loads := l
        program := program.push (.row next slot)
      reg := reg.set! a (some next)
      next := next + 1
    -- The node itself: a member gets an instruction and a register; a result
    -- gets a `sum` or `weight` instruction.
    let ra (v : Var) : Nat := reg[v]!.getD 0
    let result : Option Instr := match op with
      | .add a b => some (.add next (ra a) (ra b))
      | .sub a b => some (.sub next (ra a) (ra b))
      | .mul a b => some (.mul next (ra a) (ra b))
      | .scale c a => some (.scale next c (ra a))
      | .sigmoid a => some (.sigmoid next (ra a))
      | .sigmoidBack s g => some (.sigmoidBack next (ra s) (ra g))
      | _ => none
    match result, op with
    | some instr, _ =>
      program := program.push instr
      reg := reg.set! i (some next)
      next := next + 1
    | none, .sum a => program := program.push (.sum ((r.sums.findIdx? (· == i)).getD 0) (ra a))
    | none, .matTvec _ g => program := program.push (.weight (ra g))
    | none, _ => pure ()
  return { instrs := program, loads, inlined, registers := next }

/-- The group anchored at `anchor`, if `anchor` is a matvec and the region
around it fits the kernel. `claimed` nodes belong to earlier groups.

`Option` + `guard`: `guard c` stops with `none` ("no group here") when `c`
is false, so each line below is one reason not to fuse. -/
def group? (tape : Tape) (users : Array (Array Var)) (outputs : Array Var)
    (subgroupSize : Nat) (claimed : Array Bool) (anchor : Var) : Option Group := do
  let .matvec A x := tape[anchor]!.op | none
  let [rows, cols] := tape[A]!.shape | none
  guard (cols ≤ entriesPerLane * subgroupSize)  -- a row must fit in registers
  let region := grow tape claimed anchor A rows
  guard (region.sums.size ≤ maxSums && (region.sums.size > 0 || region.matTvec.isSome))
  guard (region.selfContained tape users outputs)
  let prog := compileRegion tape users outputs anchor region
  guard (prog.registers ≤ maxRegisters && prog.loads.size ≤ maxLoads &&
    prog.instrs.size ≤ maxInstructions && (constants prog.instrs).size ≤ maxConstants)
  let members := (Array.range tape.size).filter fun v => region.member[v]! || prog.inlined.contains v
  return { matvec := anchor, matrix := A, vector := x, rows, cols, members, loads := prog.loads,
           sums := region.sums, matTvec := region.matTvec, program := prog.instrs }

/-- Every group in the tape, earliest anchor first. A node belongs to at most
one group: later groups can't claim nodes an earlier one took. -/
def find (tape : Tape) (outputs : Array Var) (subgroupSize : Nat) : Array Group := Id.run do
  let us := users tape
  let mut claimed := Array.replicate tape.size false
  let mut groups := #[]
  for i in [0:tape.size] do
    if claimed[i]! then continue
    if let some g := group? tape us outputs subgroupSize claimed i then
      groups := groups.push g
      for v in g.members ++ g.sums ++ g.matTvec.toArray do
        claimed := claimed.set! v true
  return groups

end LeanGrad.Fusion

end
