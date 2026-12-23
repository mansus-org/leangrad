"""Chapter 6 (docs/06-floating-point-and-checking.md): the reference interpreter, in float64 (numpy).
Twin of LeanGrad/Cpu.lean.

Before making anything fast, we need something we trust. `run` evaluates a
tape one node at a time in 64-bit floats, each op written as directly as the
math in tape.py says. It is the ground truth for the gradient check and for
every GPU plan, fused or not: when they disagree, the fast path is wrong until
proven otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .tape import RMS_EPS, ROPE_BASE, Tape

Env = Mapping[str, np.ndarray]  # values of the input/param leaves, by name


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _log_sum_exp(x: np.ndarray) -> np.ndarray:
    """log(sum(exp(row))) for every row, computed as max + log(sum(exp(x - max)))
    so that no exp overflows."""
    mx = x.max(axis=1, keepdims=True)
    return (mx + np.log(np.exp(x - mx).sum(axis=1, keepdims=True)))[:, 0]


def _rope(x: np.ndarray, sign: float) -> np.ndarray:
    """Rotate column pair (2p, 2p+1) of row t by angle sign * t * base^(-2p/cols)."""
    rows, cols = x.shape
    angle = sign * np.arange(rows)[:, None] * ROPE_BASE ** (-np.arange(0, cols, 2) / cols)[None, :]
    c, s = np.cos(angle), np.sin(angle)
    out = np.empty_like(x)
    out[:, 0::2] = x[:, 0::2] * c - x[:, 1::2] * s
    out[:, 1::2] = x[:, 0::2] * s + x[:, 1::2] * c
    return out


def run(tape: Tape, env: Env) -> list[np.ndarray]:
    """The value of every node, in tape order. Each node's arguments were
    computed earlier (they have smaller indices), so one pass suffices."""
    vals: list[np.ndarray] = []
    for node in tape.nodes:
        a = [vals[i] for i in node.args]
        match node.op:
            case "input" | "param":
                x = np.asarray(env[node.name], dtype=np.float64).reshape(node.shape)
            case "fill":
                x = np.full(node.shape, node.c)
            case "add":
                x = a[0] + a[1]
            case "sub":
                x = a[0] - a[1]
            case "mul":
                x = a[0] * a[1]
            case "scale":
                x = node.c * a[0]
            case "sigmoid":
                x = _sigmoid(a[0])
            case "sigmoid_back":  # a[0] = s = sigmoid(x), so sigmoid'(x) = s (1 - s)
                x = a[1] * a[0] * (1 - a[0])
            case "matvec":
                x = a[0] @ a[1]
            case "mattvec":
                x = a[0].T @ a[1]
            case "outer":
                x = np.outer(a[0], a[1])
            case "sum":
                x = np.asarray(a[0].sum())
            case "expand":
                x = np.full(node.shape, a[0])
            # Matrix products.
            case "matmul":
                x = a[0] @ a[1]
            case "matmul_nt":
                x = a[0] @ a[1].T
            case "matmul_tn":
                x = a[0].T @ a[1]
            # Transformer ops, row by row.
            case "silu":
                x = a[0] * _sigmoid(a[0])
            case "silu_back":
                s = _sigmoid(a[0])
                x = a[1] * s * (1 + a[0] * (1 - s))
            case "rmsnorm":
                r = 1 / np.sqrt((a[0] ** 2).mean(axis=1, keepdims=True) + RMS_EPS)
                x = a[0] * r
            case "rmsnorm_back":  # r g - r^3 x (sum of g x) / cols
                xs, g = a
                r = 1 / np.sqrt((xs ** 2).mean(axis=1, keepdims=True) + RMS_EPS)
                dot = (g * xs).sum(axis=1, keepdims=True)
                x = r * g - r ** 3 * xs * dot / xs.shape[1]
            case "causal_softmax":  # row i keeps columns j <= i
                rows, cols = node.shape
                visible = np.arange(cols)[None, :] <= np.arange(rows)[:, None]
                masked = np.where(visible, a[0], -np.inf)
                e = np.exp(masked - masked.max(axis=1, keepdims=True))
                x = e / e.sum(axis=1, keepdims=True)
            case "softmax_back":  # s (g - sum of g s)
                s, g = a
                x = s * (g - (g * s).sum(axis=1, keepdims=True))
            case "rope":
                x = _rope(a[0], node.c)
            case "embed":
                x = a[0][a[1].astype(np.int64)]
            case "embed_back":  # scatter-add the rows of g into the rows they came from
                x = np.zeros(node.shape)
                np.add.at(x, a[0].astype(np.int64), a[1])
            case "cross_entropy":
                ids = a[1].astype(np.int64)
                x = _log_sum_exp(a[0]) - a[0][np.arange(len(ids)), ids]
            case "cross_entropy_back":  # (softmax - onehot) * g
                ids = a[1].astype(np.int64)
                p = np.exp(a[0] - _log_sum_exp(a[0])[:, None])
                p[np.arange(len(ids)), ids] -= 1
                x = p * a[2][:, None]
            case op:
                raise ValueError(f"unknown op {op}")
        vals.append(x)
    return vals
