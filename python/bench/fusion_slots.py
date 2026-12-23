"""Chapter 15 (docs/15-fusion.md): how fast is the fused step for each launch size?

`rowfused` launches a fixed number of subgroups that loop over the rows
(grid-stride), each adding its rows into its own slot of partial results.
Too few subgroups leave memory idle; past what fits on the GPU at once, the
extra subgroups wait for a second round. This sweeps the number and prints
ms per training step of the 512 MiB perceptron (unfused first, for scale).

Inside nix-shell, from python/:
    uv run bench/fusion_slots.py [--device N] [--slots 128 256 512 ...]
"""

import argparse
import sys
import time

import numpy as np

from leangrad import Tape, grad
from leangrad.gpu import backend, plan, vulkan


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--batch", type=int, default=131072)
    args.add_argument("--features", type=int, default=1024)
    args.add_argument("--slots", type=int, nargs="+", default=[128, 256, 384, 448, 512, 576, 640, 768, 1024, 2048])
    args.add_argument("--steps", type=int, default=40)
    opts = args.parse_args()

    B, n = opts.batch, opts.features
    rng = np.random.default_rng(0)
    data = {"X": rng.random((B, n), dtype=np.float32) * 2 - 1, "y": rng.random(B, dtype=np.float32),
            "w": np.zeros(n), "b": np.zeros(())}
    t = Tape()
    X, y = t.input("X", (B, n)), t.input("y", (B,))
    w, b = t.param("w", (n,)), t.param("b", ())
    d = t.sub(t.sigmoid(t.add(t.matvec(X, w), t.expand(b, (B,)))), y)
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    outputs = [loss, *grad(t, loss, [w, b])]
    gpu = vulkan.Backend(opts.device)

    def ms_per_step(fuse: bool) -> float:
        compiled = backend.Compiled(gpu, t, outputs, fuse=fuse)
        compiled.write(data)
        for _ in range(5):
            compiled.run()
        start = time.perf_counter()
        for _ in range(opts.steps):
            compiled.run()
        return (time.perf_counter() - start) * 1e3 / opts.steps

    print(f"{B} x {n} on {gpu.device}, subgroups of {gpu.subgroup_size}")
    print(f"unfused:            {ms_per_step(False):.2f} ms")
    for slots in opts.slots:
        plan.FUSED_SUBGROUPS = slots
        print(f"fused, {slots:5} slots: {ms_per_step(True):.2f} ms", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
