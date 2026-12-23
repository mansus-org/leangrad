"""Chapter 22 (docs/22-generating-text.md): an inference engine for the tiny transformer.

Loads the model examples/transformer.py trained (examples/work/tiny.npz), then:

    1. check     the decoder (KV cache + one fused kernel per block,
                 leangrad/infer.py) must give the same logits as the training
                 tape, at every position of a sequence
    2. measure   tokens per second without a cache (the training tape's
                 forward pass over the whole window, for every new token) and
                 with the decoder
    3. sample    text from a prompt

Inside nix-shell, from python/:  uv run examples/generate.py [--device 0] [--prompt "def "]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from leangrad import Tape
from leangrad import transformer as tf
from leangrad.gpu import vulkan
from leangrad.gpu.backend import Compiled
from leangrad.gradcheck import max_rel_err
from leangrad.infer import Decoder, generate, sample

from transformer import MODEL, corpus  # examples/transformer.py


def load() -> tuple[tf.Config, tf.Chars, dict[str, np.ndarray]]:
    f = np.load(MODEL)
    alphabet = [str(c) for c in f["alphabet"]]
    cfg = tf.Config(vocab=len(alphabet), dim=int(f["dim"]), heads=int(f["heads"]),
                    layers=int(f["layers"]), hidden=int(f["hidden"]))
    chars = tf.Chars("".join(alphabet))
    return cfg, chars, {name: f[name] for name in tf.shapes(cfg)}


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--prompt", default="-- The ")
    args.add_argument("--tokens", type=int, default=300)
    args.add_argument("--temperature", type=float, default=0.8)
    opts = args.parse_args()

    cfg, chars, params = load()
    gpu = vulkan.Backend(opts.device)
    T = 128
    forward = Tape()
    logits, _, _ = tf.build(forward, cfg, T)
    window = Compiled(gpu, forward, [logits])  # the training model, forward only
    window.write(params)
    decoder = Decoder(gpu, cfg, max_len=512)
    decoder.load(params)

    # 1. Check: same logits, position by position.
    text = corpus()
    tokens = chars.encode(text[1000:1000 + T])
    window.write({"ids": tokens, "targets": np.zeros(T)})
    expected = window.run()[0]
    decoder.reset()
    err = max(max_rel_err(decoder.step(int(tok)), expected[t]) for t, tok in enumerate(tokens))
    print(f"decoder vs training tape, {T} positions: max rel err {err:.2e}")

    # 2. Measure. No cache: every new token reruns the whole window.
    rng = np.random.default_rng(0)
    steps = 100
    start = time.perf_counter()
    context = list(tokens[:1])
    for _ in range(steps):
        ids = np.zeros(T)
        ids[:len(context)] = context[-T:]
        window.write({"ids": ids})
        context.append(sample(window.run()[0][min(len(context), T) - 1], opts.temperature, rng))
    naive = steps / (time.perf_counter() - start)
    start = time.perf_counter()
    generate(decoder, list(tokens[:1]), steps, opts.temperature, rng)
    cached = steps / (time.perf_counter() - start)
    print(f"tokens/s: whole window per token {naive:,.0f}; KV cache + fused blocks {cached:,.0f} "
          f"({cached / naive:.1f}x)")

    # 3. Sample.
    out = generate(decoder, list(chars.encode(opts.prompt)), opts.tokens, opts.temperature, rng)
    print(f"\nsample (temperature {opts.temperature}):\n{chars.decode(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
