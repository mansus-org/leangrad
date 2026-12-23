"""Chapter 22 (docs/22-generating-text.md): generating text fast, with a KV cache and
one fused kernel per transformer block.

THE NAIVE WAY. To generate token t + 1, run the whole model on tokens 0..t and
read the last row of logits; repeat for every new token. Each step redoes all
the work of the previous one: a 100-token sample costs ~100 full sequences.

A KV CACHE. In a causal transformer, token j's keys and values never change
once computed (they depend only on tokens 0..j). So keep them: each new token
computes only ITS OWN q, k, v, appends k and v to a per-layer cache, and
attends over the cache. Work per token becomes one token's worth (plus a
growing but cheap attention over the cache).

FUSION FOR DECODING. One token's work is tiny (vectors of d = 64 numbers), so
the cost is the number of kernel launches and barriers. decode_block.comp does
a whole block in one dispatch, so a token costs five dispatches in all:

    embed (1) -> decode_block (1 per layer) -> rmsnorm (1) -> matmul with W_out (1)

The recording is made once; each step only writes the token and its position
into small buffers, replays it, and reads the logits back.
"""

from __future__ import annotations

import numpy as np

from . import transformer as tf
from .gpu.plan import Dispatch

MAX_DIM, MAX_HIDDEN, MAX_POSITIONS = 256, 256, 1024  # decode_block.comp: MAXD, MAXF, MAXT


def pack_layer(cfg: tf.Config, params: dict[str, np.ndarray], layer: int) -> np.ndarray:
    """One layer's weights in decode_block.comp's layout, [Wq | Wk | Wv | Wo | W1 | W3 | W2].
    The per-head matrices sit side by side: Wq, Wk, Wv by columns (head h owns
    columns h*dh .. h*dh + dh - 1), Wo by rows. Concatenating the heads' outputs
    and multiplying by the stacked Wo equals the training model's sum over heads."""
    heads = range(cfg.heads)
    w = lambda name: params[f"l{layer}.{name}"]  # noqa: E731
    by_cols = lambda m: np.concatenate([w(f"h{h}.{m}") for h in heads], axis=1)  # noqa: E731
    wo = np.concatenate([w(f"h{h}.o") for h in heads], axis=0)
    return np.concatenate([m.ravel() for m in (by_cols("q"), by_cols("k"), by_cols("v"), wo,
                                                w("w1"), w("w3"), w("w2"))])


class Decoder:
    """Token-by-token generation on a backend, with a KV cache: `reset()`, then
    `step(token)` for each token in order; each step returns the logits for the
    token after it."""

    def __init__(self, backend, cfg: tf.Config, max_len: int) -> None:
        if cfg.dim > MAX_DIM or cfg.hidden > MAX_HIDDEN or max_len > MAX_POSITIONS:
            raise ValueError("model or context too large for decode_block.comp")
        self.cfg, self.max_len, self.pos = cfg, max_len, 0
        d, V, f = cfg.dim, cfg.vocab, cfg.hidden
        # Buffers, by name: the token's residual stream x, its id, its position,
        # the embedding table, the final normalized vector, the logits, W_out,
        # then per layer its packed weights and its K and V caches.
        sizes = {"x": d, "ids": 1, "state": 1, "embed": V * d, "final": d, "logits": V, "out": d * V}
        for layer in range(cfg.layers):
            sizes |= {f"w{layer}": 4 * d * d + 3 * d * f, f"k{layer}": max_len * d, f"v{layer}": max_len * d}
        self.ids = {name: i for i, name in enumerate(sizes)}
        b = self.ids
        self.program = backend.program(list(sizes.values()), [])
        self.program.dispatch(Dispatch("embed", (b["x"], b["embed"], b["ids"]), (1, d, 0, 0), (d + 63) // 64))
        for layer in range(cfg.layers):
            self.program.dispatch(Dispatch("decode_block", (b["x"], b[f"w{layer}"], b[f"k{layer}"],
                                                            b[f"v{layer}"], b["state"]), (d, cfg.heads, f, 0), 1))
        self.program.dispatch(Dispatch("rmsnorm", (b["final"], b["x"]), (1, d, 0, 0), 1))
        self.program.dispatch(Dispatch("matmul", (b["logits"], b["final"], b["out"]), (1, V, d, 0), (V + 63) // 64))
        self.program.finish([b["logits"]])

    def load(self, params: dict[str, np.ndarray]) -> None:
        """Copy the weights in (the layers packed for decode_block)."""
        self.program.write(self.ids["embed"], params["embed"])
        self.program.write(self.ids["out"], params["out"])
        for layer in range(self.cfg.layers):
            self.program.write(self.ids[f"w{layer}"], pack_layer(self.cfg, params, layer))

    def reset(self) -> None:
        """Start a new sequence (old cache rows are simply overwritten)."""
        self.pos = 0

    def step(self, token: int) -> np.ndarray:
        """Feed the next token; returns the logits for the one after it."""
        if self.pos >= self.max_len:
            raise ValueError(f"context full ({self.max_len} tokens)")
        self.program.write(self.ids["ids"], np.array([token]))
        self.program.write(self.ids["state"], np.array([self.pos]))
        self.program.run()
        self.pos += 1
        return self.program.read(self.ids["logits"])


def sample(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Pick the next token: the most likely one at temperature 0, otherwise at
    random from softmax(logits / temperature). Below 1, temperature sharpens the
    distribution (safer, duller text); above 1 it flattens it."""
    if temperature == 0:
        return int(np.argmax(logits))
    z = logits / temperature
    p = np.exp(z - z.max())
    return int(rng.choice(len(p), p=p / p.sum()))


def generate(decoder: Decoder, prompt: list[int], count: int, temperature: float,
             rng: np.random.Generator) -> list[int]:
    """The prompt followed by `count` generated tokens. The prompt is fed one
    token at a time to fill the cache ("prefill"; real engines do it with the
    big full-sequence kernels, all prompt tokens at once)."""
    decoder.reset()
    for token in prompt[:-1]:
        decoder.step(token)
    logits = decoder.step(prompt[-1])
    out = list(prompt)
    for _ in range(count):
        out.append(sample(logits, temperature, rng))
        if len(out) >= decoder.max_len:
            break
        logits = decoder.step(out[-1])
    return out
