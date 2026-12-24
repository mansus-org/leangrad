"""Chapter 13 (docs/13-from-tape-to-gpu-work.md): turning a tape into GPU work.
Twin of LeanGrad/Gpu/Plan.lean, function for function.

WHAT A GPU NEEDS TO HEAR. A GPU doesn't run a tape. It runs *kernels* (small
programs, in gpu/kernels/) over *buffers* (arrays in GPU memory). So this file
answers one question: which buffers, and which kernel launches ("dispatches"),
in which order? The answer is a `Plan`:

  sizes        one float32 buffer per tape node (node i <-> buffer i), plus
               scratch buffers some kernels need for partial results
  dispatches   kernel launches: kernel name, buffers (output first), small
               arguments (push constants), number of workgroups

`plan` builds it in four steps:
  1. fusion        fusion.find picks regions to run as one `rowfused` pass
  2. lowering      every other node becomes one or two dispatches (lower_node)
  3. pruning       dispatches no requested output needs are dropped (prune)
  4. scheduling    dispatches are sorted by dependency level (by_level), so
                   the runtime needs one barrier per level, no more

This file only plans; backend.py hands the plan to a GPU API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fusion
from ..tape import Tape, Var

GROUP_SIZE = 64  # threads per workgroup of the element-wise kernels
ROWS_PER_CHUNK = 512  # rows per chunk of mattvec_partial (see its .comp file)
# Subgroups a rowfused launch aims for: about as many as the GPU can run at
# once. On the Radeon 8060S, 448 to 512 give 2.69 ms per perceptron step;
# 256 gives 3.31 and 1024 gives 3.27 (docs/15-fusion.md; bench/fusion_slots.py).
FUSED_SUBGROUPS = 512


@dataclass(frozen=True)
class Dispatch:
    """One kernel launch (see gpu/kernels/common.glsl for the kernel side)."""

    kernel: str  # a kernel name, see `kernels` in lakefile.lean
    buffers: tuple[int, ...]  # bound to bindings 0, 1, ...; binding 0 is the one it writes
    push: tuple[int, int, int, int]  # push constants m, n, k, u (each kernel's header says what)
    groups: int  # workgroups to launch
    spec: tuple[int, ...] = ()  # specialization constants: rowfused gets its program this way


@dataclass(frozen=True)
class Plan:
    sizes: list[int]  # buffer i < len(tape.nodes) holds node i (size 0 if it lives in registers)
    dispatches: list[Dispatch]
    groups: list[fusion.Group] = field(default_factory=list)


def _ceil_div(a: int, b: int) -> int:
    """How many groups of b cover a items."""
    return (a + b - 1) // b


def _bits(c: float) -> int:
    """A float's float32 bits, as an integer (how floats travel in push constants)."""
    return int(np.float32(c).view(np.uint32))


def segsum(out: int, a: int, rows: int, stride: int, offset: int, count: int) -> Dispatch:
    """A segsum launch: o[j] = sum over i < rows of a[i * stride + offset + j], for j < count."""
    return Dispatch("segsum", (out, a), (rows, stride, offset, count), _ceil_div(count, GROUP_SIZE))


# Step 2: lowering, one node at a time.

def lower_node(tape: Tape, i: int, sizes: list[int]) -> list[Dispatch]:
    """The dispatches that compute node i on its own; scratch buffers they need
    are appended to `sizes`. Most ops are one dispatch over one thread per
    output entry; `sum`, `matvec` and `mattvec` are explained in their kernels' files."""
    node = tape.nodes[i]
    n, a = node.numel, node.args
    numel = lambda v: tape.nodes[v].numel  # noqa: E731
    shape = lambda v: tape.nodes[v].shape  # noqa: E731
    match node.op:
        case "input" | "param":
            return []  # written by the host, not by a kernel
        case "sum":
            return [Dispatch("sum", (i, a[0]), (0, numel(a[0]), 0, 0), 1)]
        case "matvec":  # one subgroup per row, grid-strided
            return [Dispatch("matvec", (i, *a), (n, numel(a[1]), 0, 0), min(65535, _ceil_div(n, 4)))]
        case "mattvec":  # A is m x k: partial sums per chunk of rows, then add the chunks
            m, k = numel(a[1]), n
            chunks = _ceil_div(m, ROWS_PER_CHUNK)
            scratch = len(sizes)  # a new buffer: chunks x k partial sums
            sizes.append(chunks * k)
            return [Dispatch("mattvec_partial", (scratch, *a), (m, k, ROWS_PER_CHUNK, 0),
                             chunks * _ceil_div(k, GROUP_SIZE)),
                    segsum(i, scratch, chunks, k, 0, k)]
        case "outer":
            return [Dispatch("outer", (i, *a), (numel(a[0]), numel(a[1]), 0, 0), _ceil_div(n, GROUP_SIZE))]
        # Matrix products: one workgroup per 64 x 64 tile of C (gpu/kernels/gemm.comp).
        # The inner dimension is A's columns (A's rows for A^T B).
        case "matmul" | "matmul_nt" | "matmul_tn":
            m, cols = node.shape
            k = shape(a[0])[0] if node.op == "matmul_tn" else shape(a[0])[1]
            return [Dispatch(node.op, (i, *a), (m, cols, k, 0), _ceil_div(m, 64) * _ceil_div(cols, 64))]
        # Row-wise ops: one workgroup per row (gpu/kernels/rows.glsl).
        case "rmsnorm" | "rmsnorm_back" | "causal_softmax" | "softmax_back" | "cross_entropy_back":
            rows, cols = node.shape
            return [Dispatch(node.op, (i, *a), (rows, cols, 0, 0), rows)]
        case "cross_entropy":  # one row of logits per output entry
            rows, cols = shape(a[0])
            return [Dispatch("cross_entropy", (i, *a), (rows, cols, 0, 0), rows)]
        case "rope":  # one thread per column pair; C = the direction of rotation
            rows, cols = node.shape
            return [Dispatch("rope", (i, *a), (rows, cols, 0, _bits(node.c)), _ceil_div(n // 2, GROUP_SIZE))]
        case "embed":  # one thread per output entry
            rows, cols = node.shape
            return [Dispatch("embed", (i, *a), (rows, cols, 0, 0), _ceil_div(n, GROUP_SIZE))]
        case "embed_back":  # one thread per table entry, looping over the tokens
            rows, cols = node.shape
            return [Dispatch("embed_back", (i, *a), (rows, cols, numel(a[0]), 0), _ceil_div(n, GROUP_SIZE))]
        case op:  # element-wise (incl. silu): pc.n = entries, C = the constant of fill / scale
            return [Dispatch(op, (i, *a), (0, n, 0, _bits(node.c)), _ceil_div(n, GROUP_SIZE))]


def lower_group(g: fusion.Group, subgroup_size: int, sizes: list[int]) -> list[Dispatch]:
    """One `rowfused` pass for a fused group, then a `segsum` per result.
    rowfused writes each subgroup's partial results to its own slot of a
    scratch buffer, [A^T g (cols values), sum 0, sum 1, ...], which is appended
    to `sizes`; the segsums add the slots up into the result nodes' buffers."""
    per_group = max(1, GROUP_SIZE // subgroup_size)  # subgroups per 64-thread workgroup
    workgroups = max(1, min(_ceil_div(g.rows, per_group), FUSED_SUBGROUPS // per_group))
    slots = workgroups * per_group  # one per subgroup launched
    stride = g.cols + len(g.sums)  # floats per slot
    partials = len(sizes)
    sizes.append(slots * stride)
    # Unused load slots still need a buffer bound to them: any input will do.
    loads = g.loads + [g.matrix] * (fusion.MAX_LOADS - len(g.loads))
    out = [Dispatch("rowfused", (partials, g.matrix, g.vector, *loads), (g.rows, g.cols, 0, 0),
                    workgroups, tuple(g.specialization()))]
    out += [segsum(s, partials, slots, stride, g.cols + q, 1) for q, s in enumerate(g.sums)]
    if g.mattvec is not None:
        out.append(segsum(g.mattvec, partials, slots, stride, 0, g.cols))
    return out


# Steps 3 and 4: pruning and scheduling. Every buffer is written by exactly one
# dispatch (the tape is SSA, and so is the plan), so "who computes buffer b?"
# has one answer: _writers.

def _writers(dispatches: list[Dispatch]) -> dict[int, int]:
    """For each buffer a kernel writes, the index of that dispatch."""
    return {d.buffers[0]: k for k, d in enumerate(dispatches)}


def prune(outputs: list[int], dispatches: list[Dispatch]) -> list[Dispatch]:
    """Only the dispatches some output depends on: walk backwards from the
    outputs through the writers of every buffer read, like a garbage collector
    marking what is reachable."""
    writer = _writers(dispatches)
    keep, seen, todo = set(), set(), list(outputs)
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        if (k := writer.get(b)) is not None:
            keep.add(k)
            todo.extend(dispatches[k].buffers[1:])  # its inputs
    return [d for k, d in enumerate(dispatches) if k in keep]


def by_level(dispatches: list[Dispatch]) -> list[Dispatch]:
    """Sort dispatches by dependency level: level 0 reads only what the host
    wrote, level k + 1 reads something level k wrote. Dispatches on one level
    never depend on each other, so the backends need barriers only between
    levels. Levels are found by relaxation: raise each dispatch to one above
    its deepest input's writer until nothing changes."""
    writer = _writers(dispatches)
    level = [0] * len(dispatches)
    for _ in dispatches:  # relax until stable: one round per level at most
        changed = False
        for k, d in enumerate(dispatches):
            l = max((level[w] + 1 for b in d.buffers[1:] if (w := writer.get(b, k)) != k), default=0)
            if l != level[k]:
                level[k], changed = l, True
        if not changed:
            break
    # Stable sort by level: the original order is kept inside each level.
    return [d for _, _, d in sorted((l, k, d) for k, (l, d) in enumerate(zip(level, dispatches)))]


def plan(tape: Tape, outputs: list[Var], fuse: bool = True, subgroup_size: int = 32) -> Plan:
    """Lower `tape` to a plan that computes `outputs` (all four steps)."""
    # 1. Fusion: which nodes a fused pass takes over.
    groups = fusion.find(tape, outputs, subgroup_size) if fuse else []
    in_registers = {v for g in groups for v in g.members}  # members: no buffer needed
    by_group = in_registers | {v for g in groups for v in [*g.sums, g.mattvec] if v is not None}
    sizes = [0 if i in in_registers else node.numel for i, node in enumerate(tape.nodes)]
    # 2. Lowering: every other node on its own, then each fused group.
    out: list[Dispatch] = []
    for i in range(len(tape.nodes)):
        if i not in by_group:
            out += lower_node(tape, i, sizes)
    for g in groups:
        out += lower_group(g, subgroup_size, sizes)
    # 3 and 4. Pruning, then scheduling.
    return Plan(sizes, by_level(prune(outputs, out)), groups)
