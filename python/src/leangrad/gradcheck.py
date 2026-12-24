"""Chapter 6 (docs/06-floating-point-and-checking.md): gradient checking. Twin of LeanGrad/GradCheck.lean.

WHY. `grad` (autodiff.py) is clever, and clever code has bugs. A derivative can
be checked against its definition with no cleverness at all: nudge one input
entry a little in each direction and see how the loss moves,

    dL/dx_k ~ (L(x + h e_k) - L(x - h e_k)) / 2h        (error O(h^2))

(e_k: 1 at position k, 0 elsewhere). The symmetric "central" difference
cancels the error terms proportional to h; with h = 1e-5, analytic and numeric
gradients agree to ~1e-10 in float64. It costs two forward passes per entry,
so it is for small problems, which is enough: a wrong VJP is wrong at any size.

Also here: `max_rel_err`, the error metric every check uses, and `uniforms`,
test data that comes out the same in Lean and Python.
"""

from __future__ import annotations

import numpy as np

from . import cpu
from .tape import Tape, Var


def numeric_grad(tape: Tape, loss: Var, env: cpu.Env, name: str, h: float = 1e-5) -> np.ndarray:
    """Central-difference estimate of d loss / d x for every entry x of the leaf
    `name`. Runs only the forward part of the tape (the nodes up to `loss`)."""
    forward = Tape()
    forward.nodes = tape.nodes[: loss + 1]
    x = np.asarray(env[name], dtype=np.float64)
    g = np.empty(x.size)
    for k in range(x.size):
        up, down = x.copy(), x.copy()
        up.flat[k] += h
        down.flat[k] -= h
        g[k] = (cpu.run(forward, {**env, name: up})[loss] - cpu.run(forward, {**env, name: down})[loss]) / (2 * h)
    return g.reshape(x.shape)


def max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """max_k |a_k - b_k| / max(1, |a_k|, |b_k|): relative, but absolute below 1."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b) / np.maximum(1, np.maximum(np.abs(a), np.abs(b))), initial=0))


def uniforms(seed: int, count: int, scale: float = 1.0) -> np.ndarray:
    """Deterministic uniform samples in [-scale, scale), from a 64-bit LCG: test
    data that comes out the same in Lean and Python (LeanGrad.uniforms)."""
    s, out = seed, np.empty(count)
    for k in range(count):
        s = (s * 6364136223846793005 + 1442695040888963407) % 2**64
        out[k] = scale * ((s >> 11) / 9007199254740992.0 * 2 - 1)
    return out
