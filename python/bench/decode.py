"""Chapter 22 (docs/22-generating-text.md): where a generated token's time goes.

The decoder (leangrad/infer.py) makes one token per run of a recorded
program: embed, one fused decode_block per layer, a final rmsnorm, and the
output matmul. This times, on the trained tiny model:
  1. a program with one tiny dispatch: the fixed cost of a submit and a wait
     on the fence, whatever the work;
  2. the decoder's whole program, at three positions (attention reads more
     cached rows as the position grows);
  3. one decode_block on its own.
Together they show how much of a token is overhead and how much is work.

Inside nix-shell, from python/, after examples/transformer.py has saved a model:
    uv run bench/decode.py [--device 0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from leangrad.gpu import vulkan
from leangrad.gpu.plan import Dispatch
from leangrad.infer import Decoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from generate import load  # noqa: E402  (the saved model's loader)


def per_run(program, runs: int) -> float:
    """Microseconds per run, after a warm-up."""
    for _ in range(50):
        program.run()
    start = time.perf_counter()
    for _ in range(runs):
        program.run()
    return (time.perf_counter() - start) / runs * 1e6


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--device", type=int, default=0)
    opts = args.parse_args()
    gpu = vulkan.Backend(opts.device)
    cfg, _, params = load()
    print(f"tiny model: {cfg.layers} blocks, d = {cfg.dim}, on {gpu.device}")

    tiny = gpu.program([64], [])
    tiny.dispatch(Dispatch("fill", (0,), (0, 64, 0, 0), 1))
    tiny.finish([0])
    print(f"one tiny dispatch:            {per_run(tiny, 2000):6.0f} µs per run (submit + wait)")

    decoder = Decoder(gpu, cfg, max_len=512)
    decoder.load(params)
    for position in (0, 127, 255):
        decoder.program.write(decoder.ids["state"], np.array([position]))
        print(f"whole decoder, position {position:3}:  {per_run(decoder.program, 500):6.0f} µs per token")

    # One decode_block alone: buffers x, packed weights, K cache, V cache, state (the position).
    weights = 4 * cfg.dim ** 2 + 3 * cfg.dim * cfg.hidden
    block = gpu.program([cfg.dim, weights, 512 * cfg.dim, 512 * cfg.dim, 1], [])
    block.write(4, np.array([127]))
    block.dispatch(Dispatch("decode_block", (0, 1, 2, 3, 4), (cfg.dim, cfg.heads, cfg.hidden, 0), 1))
    block.finish([0])
    print(f"one decode_block, position 127: {per_run(block, 500):6.0f} µs per run (including submit + wait)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
