"""Chapter 15 (docs/15-fusion.md): kernel fusion, one pass over a matrix instead of two.
Twin of LeanGrad/Gpu/Fusion.lean, function for function.

THE PROBLEM. The perceptron's tape reads X twice: forward in `matvec X w`,
backward in `mattvec X g`. X is 512 MiB and everything else is tiny, so
reading X is the whole cost of a training step, and reading it twice doubles it.

THE OBSERVATION. Everything between those two nodes is *row-local*:
element-wise ops on [B] vectors, where entry r depends only on entry r of the
inputs (z = X.w + b, sigmoid(z), sigmoid(z) - y, ...). So one kernel can take
row r of X, do the dot product, run those nodes on single numbers to get g_r,
and add g_r * X[r] into X^T g while the row is still in registers: X is read once.

WHAT THIS FILE DOES. `find` looks for such regions ("groups") on the tape. For
each one it compiles the row-local nodes into a *row program*: a few
instructions on single numbers, run once per row by the `rowfused` kernel
(gpu/kernels/rowfused.comp). The tape itself is not changed: fusion only
decides how to run it, so the CPU interpreter remains the reference.

A group, anchored at a node `matvec A x` with A : [m, n]:
  members   nodes computed in registers and never stored: the matvec, then
            every row-local node of shape [m] that reads a member and reads
            nothing else that depends on the matvec (so one pass suffices)
  sums      `sum` of a member: added up over the rows during the pass
  mattvec   one `mattvec A g` with g a member: accumulated during the pass
  loads     what members read from outside: [m] vectors (one entry per row)
            and scalars broadcast with `expand`
A group is fused only if no member is needed outside it, because the kernel
stores no rows: it writes only the sums and A^T g.

`group` builds a group in three steps, each its own function below:
  1. grow               which nodes could the pass compute?
  2. self_contained     is any of them needed outside the pass?
  3. compile_region     turn them into a row program
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..tape import Tape, Var

# Limits of the `rowfused` kernel: they must match gpu/kernels/rowfused.comp.
ENTRIES_PER_LANE = 16  # MAXK: a row must fit in one subgroup's registers
MAX_REGISTERS = 32  # MAXREG
MAX_SUMS = 4  # MAXSUMS
MAX_LOADS = 4  # bindings 3 to 6
MAX_INSTRUCTIONS = 32  # MAXINSTR
MAX_CONSTANTS = 8  # MAXCONST: distinct float constants

# Opcodes of a row program (OP_* in rowfused.comp). Register 0 holds the row's
# dot product z = A[r].x; an instruction is (opcode, dst, x, y), where x and y
# are registers, load slots or constants depending on the opcode.
CONST, ROW, SCALAR, ADD, SUB, MUL, SCALE, SIGMOID, SIGMOID_BACK, SUM, WEIGHT = range(11)

ROW_LOCAL = {"add", "sub", "mul", "scale", "sigmoid", "sigmoid_back"}  # element-wise ops


@dataclass(frozen=True)
class Instr:
    """One instruction of a row program (see the opcodes above)."""

    op: int
    dst: int = 0
    x: float = 0  # register, slot or constant, depending on op
    y: float = 0

    def __str__(self) -> str:
        d, x, y = self.dst, int(self.x), int(self.y)
        return {
            CONST: f"r{d} = {self.x}",
            ROW: f"r{d} = load{x}[row]",
            SCALAR: f"r{d} = load{x}[0]",
            ADD: f"r{d} = r{x} + r{y}",
            SUB: f"r{d} = r{x} - r{y}",
            MUL: f"r{d} = r{x} * r{y}",
            SCALE: f"r{d} = {self.y} * r{x}",
            SIGMOID: f"r{d} = sigmoid r{x}",
            SIGMOID_BACK: f"r{d} = r{y} * r{x} * (1 - r{x})",
            SUM: f"sum{d} += r{x}",
            WEIGHT: f"g = r{x}",
        }[self.op]


@dataclass(frozen=True)
class Group:
    """A region of the tape that one `rowfused` pass computes."""

    matvec: Var  # the anchor, `matvec matrix vector`: register 0 of the program
    matrix: Var
    vector: Var
    rows: int
    cols: int
    members: list[Var]  # nodes that live only in registers, in tape order
    loads: list[Var]  # buffers the program loads, by slot
    sums: list[Var]  # `sum` nodes the pass produces, by slot
    mattvec: Var | None  # the `mattvec matrix g` the pass produces, if any
    program: list[Instr]

    def specialization(self) -> list[int]:
        """The program as rowfused's specialization constants (constant_id i is
        word i): the instruction count, the sum count, one word per instruction
        (op | dst << 4 | x << 9 | y << 14; zero after the last) and the float
        constants' bits. Constants are referred to by their index in
        `constants(program)`."""
        cs = constants(self.program)
        words = []
        for i in self.program:
            x, y = int(i.x), int(i.y)
            if i.op == CONST:
                x = cs.index(i.x)
            elif i.op == SCALE:
                y = cs.index(i.y)
            words.append(i.op | i.dst << 4 | x << 9 | y << 14)
        bits = [int(np.float32(c).view(np.uint32)) for c in cs]
        return ([len(self.program), len(self.sums)] + words + [0] * (MAX_INSTRUCTIONS - len(words))
                + bits + [0] * (MAX_CONSTANTS - len(cs)))

    def pretty(self) -> str:
        """Several lines: what the pass computes, its loads, and its program."""
        names = lambda vs: ", ".join(f"%{v}" for v in vs)  # noqa: E731
        results = names(self.sums + ([self.mattvec] if self.mattvec is not None else []))
        loads = ", ".join(f"load{s} = %{v}" for s, v in enumerate(self.loads))
        return "\n".join([
            f"one pass over %{self.matrix} ({self.rows} x {self.cols}) computes {results}; "
            f"{len(self.members)} nodes stay in registers ({names(self.members)})",
            f"  {loads}",
            f"  r0 = %{self.matrix}[row] · %{self.vector}",
            *(f"  {i}" for i in self.program),
        ])


def constants(program: list[Instr]) -> list[float]:
    """The distinct float constants of a program, in order of first use."""
    cs: list[float] = []
    for i in program:
        c = i.x if i.op == CONST else i.y if i.op == SCALE else None
        if c is not None and c not in cs:
            cs.append(c)
    return cs


def users(tape: Tape) -> list[list[Var]]:
    """users[v]: the nodes that read v (the tape's edges, reversed)."""
    us: list[list[Var]] = [[] for _ in tape.nodes]
    for i, node in enumerate(tape.nodes):
        for a in node.args:
            us[a].append(i)
    return us


@dataclass
class Region:
    """The nodes one pass around an anchor could compute (step 1's result)."""

    member: list[bool]  # member[v]: node v would be computed in registers
    sums: list[Var]  # `sum` nodes of members: the pass adds them up over the rows
    mattvec: Var | None  # a `mattvec A g` with g a member: the pass accumulates it

    def produces(self, v: Var) -> bool:
        """Is node v a result the pass writes out (a sum or the mattvec)?"""
        return v in self.sums or v == self.mattvec

    def self_contained(self, tape: Tape, users: list[list[Var]], outputs: list[Var]) -> bool:
        """Step 2: the kernel stores no rows, so every member must be used only
        by other members or by the pass's results, and not be a requested output."""
        return all(not self.member[v] or (v not in outputs and all(self.member[u] or self.produces(u)
                                                                    for u in users[v]))
                   for v in range(len(tape.nodes)))


def grow(tape: Tape, claimed: list[bool], anchor: Var, A: Var, rows: int) -> Region:
    """Step 1: grow the region forward from the anchor `matvec A x`. One sweep
    over the later nodes, in tape order:

    * dep[v]: v reads the matvec's result, directly or through other nodes.
      Only such nodes can belong to the region.
    * A row-local node of shape [rows] joins as a member if each argument is a
      member or doesn't depend on the matvec at all (data like y, a scalar like
      b). An argument that depends on the matvec but isn't a member (say, the
      total loss) would need a finished pass, so such nodes can't join.
    * A `sum` of a member, and one `mattvec A g` of a member, are the pass's results.

    Nodes `claimed` by an earlier group are left alone."""
    nodes = tape.nodes
    dep = [False] * len(nodes)
    dep[anchor] = True
    member = list(dep)
    sums: list[Var] = []
    mattvec: Var | None = None
    for i in range(anchor + 1, len(nodes)):
        node = nodes[i]
        if not any(dep[a] for a in node.args):
            continue
        dep[i] = True
        if claimed[i]:
            continue
        if node.op == "sum":
            if member[node.args[0]]:
                sums.append(i)
        elif node.op == "mattvec":
            if node.args[0] == A and member[node.args[1]] and mattvec is None:
                mattvec = i
        elif (node.op in ROW_LOCAL and node.shape == (rows,)
              and all(member[a] or not dep[a] for a in node.args)):
            member[i] = True
    return Region(member, sums, mattvec)


def _slot(loads: list[Var], v: Var) -> int:
    """The slot of buffer v among `loads`, adding it if new."""
    if v not in loads:
        loads.append(v)
    return loads.index(v)


@dataclass
class RowProgram:
    """A region compiled to a row program (step 3's result)."""

    instrs: list[Instr]
    loads: list[Var]  # buffers the program reads, by slot
    inlined: list[Var]  # broadcasts and constants folded into the program: no buffer needed
    registers: int  # registers used (register 0 is the dot product)


def compile_region(tape: Tape, users: list[list[Var]], outputs: list[Var], anchor: Var,
                   region: Region) -> RowProgram:
    """Step 3: compile the region into a row program, in tape order. Each member
    gets the next free register. An argument from outside the region is loaded
    into a register the first time a member reads it: a [rows] vector entry by
    entry (ROW), a broadcast scalar from entry 0 (SCALAR), a constant inline
    (CONST). Broadcasts and constants only members read need no buffer (`inlined`)."""
    nodes = tape.nodes
    reg: dict[Var, int] = {anchor: 0}  # node -> register; len(reg) is the next free one
    loads: list[Var] = []
    inlined: list[Var] = []
    program: list[Instr] = []
    for i in range(anchor + 1, len(nodes)):
        if not (region.member[i] or region.produces(i)):
            continue
        node = nodes[i]
        args = [node.args[1]] if node.op == "mattvec" else list(node.args)  # A is the kernel's own
        # Arguments from outside the pass are loaded into a register once per row.
        for a in args:
            if a in reg:
                continue
            arg = nodes[a]
            inline = a not in outputs and all(region.member[u] for u in users[a])
            if arg.op == "fill" and inline:
                program.append(Instr(CONST, len(reg), arg.c))
                inlined.append(a)
            elif arg.op == "expand" and inline:
                program.append(Instr(SCALAR, len(reg), _slot(loads, arg.args[0])))
                inlined.append(a)
            else:
                program.append(Instr(ROW, len(reg), _slot(loads, a)))
            reg[a] = len(reg)
        # The node itself: a member gets an instruction and a register; a
        # result gets a SUM or WEIGHT instruction.
        r = [reg.get(a, 0) for a in node.args]
        dst = len(reg)
        match node.op:
            case "add":
                program.append(Instr(ADD, dst, r[0], r[1]))
            case "sub":
                program.append(Instr(SUB, dst, r[0], r[1]))
            case "mul":
                program.append(Instr(MUL, dst, r[0], r[1]))
            case "scale":
                program.append(Instr(SCALE, dst, r[0], node.c))
            case "sigmoid":
                program.append(Instr(SIGMOID, dst, r[0]))
            case "sigmoid_back":
                program.append(Instr(SIGMOID_BACK, dst, r[0], r[1]))
            case "sum":
                program.append(Instr(SUM, region.sums.index(i), r[0]))
            case "mattvec":
                program.append(Instr(WEIGHT, 0, r[1]))
        if node.op in ROW_LOCAL:
            reg[i] = dst
    return RowProgram(program, loads, inlined, len(reg))


def group(tape: Tape, users: list[list[Var]], outputs: list[Var], subgroup_size: int,
          claimed: list[bool], anchor: Var) -> Group | None:
    """The group anchored at `anchor`, if it is a matvec and the region around
    it fits the kernel. `claimed` nodes belong to earlier groups. Each `return
    None` below is one reason not to fuse."""
    nodes = tape.nodes
    if nodes[anchor].op != "matvec":
        return None
    A, x = nodes[anchor].args
    if len(nodes[A].shape) != 2:
        return None
    rows, cols = nodes[A].shape
    if cols > ENTRIES_PER_LANE * subgroup_size:  # a row must fit in registers
        return None
    region = grow(tape, claimed, anchor, A, rows)
    if len(region.sums) > MAX_SUMS or not (region.sums or region.mattvec is not None):
        return None
    if not region.self_contained(tape, users, outputs):
        return None
    prog = compile_region(tape, users, outputs, anchor, region)
    if (prog.registers > MAX_REGISTERS or len(prog.loads) > MAX_LOADS
            or len(prog.instrs) > MAX_INSTRUCTIONS or len(constants(prog.instrs)) > MAX_CONSTANTS):
        return None
    members = [v for v in range(len(nodes)) if region.member[v] or v in prog.inlined]
    return Group(anchor, A, x, rows, cols, members, prog.loads, region.sums, region.mattvec, prog.instrs)


def find(tape: Tape, outputs: list[Var], subgroup_size: int) -> list[Group]:
    """Every group in the tape, earliest anchor first. A node belongs to at most
    one group: later groups can't claim nodes an earlier one took."""
    us = users(tape)
    claimed = [False] * len(tape.nodes)
    groups = []
    for i in range(len(tape.nodes)):
        if claimed[i]:
            continue
        if (g := group(tape, us, outputs, subgroup_size, claimed, i)) is not None:
            groups.append(g)
            for v in [*g.members, *g.sums, *([g.mattvec] if g.mattvec is not None else [])]:
                claimed[v] = True
    return groups
