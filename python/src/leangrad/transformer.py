"""Chapter 20 (docs/20-building-a-transformer.md): a small transformer language model, built
from the tape's ops. Every line is an op you can read in tape.py, check in
tests/test_engine.py, and run on the GPU through gpu/kernels/.

WHAT A LANGUAGE MODEL DOES. Text is cut into *tokens* (here: single
characters, numbered 0..V-1). Given tokens 0..t, the model outputs a score
(*logit*) for every possible next token; softmax turns the scores into
probabilities. Training makes the right next token likely: the loss is the
cross-entropy, -log p(right token), averaged over positions.

THE ARCHITECTURE (the same shape as Llama or Qwen, minus their size):

    x = embed(E, ids)                          [T, d]   one vector per token
    repeat `layers` times:
        x = x + attention(rmsnorm(x))          tokens look at earlier tokens
        x = x + feedforward(rmsnorm(x))        each token is transformed alone
    logits = rmsnorm(x) . W_out                [T, V]   a score per next token
    loss = mean over t of cross_entropy(logits[t], targets[t])

`x` is the *residual stream*: every block adds its result to it instead of
replacing it, which keeps gradients flowing through deep stacks.

Attention, one head (d_h = d / heads columns):
    q = rope(h . Wq), k = rope(h . Wk), v = h . Wv     [T, d_h] each
    p = causal_softmax(q . k^T / sqrt(d_h))            [T, T]   token t's weights over 0..t
    head = (p . v) . Wo                                [T, d]
Multi-head attention is the sum of the heads. (Real implementations
concatenate the heads' outputs and multiply by one big Wo; summing per-head
projections is the same thing, and needs no concatenation op.)

Feed-forward (SwiGLU): (silu(h . W1) * (h . W3)) . W2, with a hidden size f.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .tape import Tape, Var


@dataclass(frozen=True)
class Config:
    vocab: int  # V: how many different tokens
    dim: int = 64  # d: the width of the residual stream
    heads: int = 4  # attention heads; each has dim / heads columns
    layers: int = 2  # transformer blocks
    hidden: int = 128  # f: the feed-forward layer's hidden size

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


def shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    """Every parameter's name and shape, in a fixed order."""
    d, dh, f = cfg.dim, cfg.head_dim, cfg.hidden
    out = {"embed": (cfg.vocab, d)}
    for layer in range(cfg.layers):
        for head in range(cfg.heads):
            for w in "qkv":
                out[f"l{layer}.h{head}.{w}"] = (d, dh)
            out[f"l{layer}.h{head}.o"] = (dh, d)
        out[f"l{layer}.w1"] = (d, f)
        out[f"l{layer}.w3"] = (d, f)
        out[f"l{layer}.w2"] = (f, d)
    out["out"] = (d, cfg.vocab)
    return out


def init(cfg: Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random starting weights. Each matrix gets entries of size about
    1/sqrt(rows), so a product with a vector of unit-size entries also has
    unit-size entries (activations neither explode nor vanish). The matrices
    that write into the residual stream (o, w2) start smaller still, so the
    untrained blocks barely disturb it (the GPT-2 recipe)."""
    out = {}
    for name, shape in shapes(cfg).items():
        std = 1.0 if name == "embed" else 1 / sqrt(shape[0])
        if name.endswith((".o", ".w2")):
            std /= sqrt(2 * cfg.layers)
        out[name] = rng.normal(0, std, shape)
    return out


def build(t: Tape, cfg: Config, length: int, weighted: bool = False) -> tuple[Var, Var, dict[str, Var]]:
    """Record the model on tape `t` for sequences of `length` tokens. Leaves:
    inputs "ids" (the tokens) and "targets" (the next token at every position),
    and one param per entry of `shapes(cfg)`. Returns (logits, loss, params).

    The loss is the mean cross-entropy over positions, or, with `weighted`,
    sum_t weights[t] * cross_entropy[t] for an extra input "weights" : [length]
    (reinforcement learning weighs each token by how good its sequence was;
    examples/grpo.py)."""
    p = {name: t.param(name, shape) for name, shape in shapes(cfg).items()}
    ids = t.input("ids", (length,))
    targets = t.input("targets", (length,))
    scale = 1 / sqrt(cfg.head_dim)  # keeps q.k scores near unit size, so softmax isn't saturated

    x = t.embed(p["embed"], ids)  # [T, d]
    for layer in range(cfg.layers):
        # Attention: every token gathers information from the tokens before it.
        h = t.rmsnorm(x)
        attn = None
        for head in range(cfg.heads):
            w = lambda name: p[f"l{layer}.h{head}.{name}"]  # noqa: E731
            q = t.rope(1.0, t.matmul(h, w("q")))  # [T, dh], position rotated in
            k = t.rope(1.0, t.matmul(h, w("k")))
            v = t.matmul(h, w("v"))
            weights = t.causal_softmax(t.scale(scale, t.matmul_nt(q, k)))  # [T, T]
            out = t.matmul(t.matmul(weights, v), w("o"))  # [T, d]
            attn = out if attn is None else t.add(attn, out)
        x = t.add(x, attn)
        # Feed-forward (SwiGLU): every token on its own.
        h = t.rmsnorm(x)
        gate = t.silu(t.matmul(h, p[f"l{layer}.w1"]))
        up = t.matmul(h, p[f"l{layer}.w3"])
        x = t.add(x, t.matmul(t.mul(gate, up), p[f"l{layer}.w2"]))
    logits = t.matmul(t.rmsnorm(x), p["out"])  # [T, V]
    ce = t.cross_entropy(logits, targets)  # [T]: -log p(right next token)
    if weighted:
        loss = t.sum(t.mul(ce, t.input("weights", (length,))))
    else:
        loss = t.scale(1 / length, t.sum(ce))
    return logits, loss, p


class Chars:
    """The simplest tokenizer: one token per character of a fixed alphabet."""

    def __init__(self, text: str) -> None:
        self.alphabet = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.alphabet)}

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.index[c] for c in text], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.alphabet[int(i)] for i in ids)
