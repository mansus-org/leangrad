"""The n-input perceptron of Examples/Perceptron.lean, in Python (chapters 4 to 15):

    L = mean((sigmoid(X.w + b) - y)^2)        X : [B, n]  y : [B]  w : [n]  b : []

Same tape, same data (same generator), same kernels, so the numbers match the
Lean run. By default the GPU plan runs the matvec, everything row-local after
it and the backward X^T g as one pass over X (leangrad/gpu/fusion.py); --no-fuse
runs every node as its own kernel. Inside nix-shell:

    uv run examples/perceptron.py [--backend vulkan|kompute] [--device N] [--no-fuse]
"""

import argparse
import sys
import time

import numpy as np

from leangrad import Tape, cpu, grad
from leangrad.gpu.backend import Compiled
from leangrad.gradcheck import max_rel_err, numeric_grad, uniforms


def perceptron(B: int, n: int) -> tuple[Tape, int, list[int]]:
    t = Tape()
    X = t.input("X", (B, n))
    y = t.input("y", (B,))
    w = t.param("w", (n,))
    b = t.param("b", ())
    z = t.add(t.matvec(X, w), t.expand(b, (B,)))  # z = X.w + b
    d = t.sub(t.sigmoid(z), y)  # d = sigmoid(z) - y
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    return t, loss, [w, b]


def backend(name: str, device: int):
    if name == "vulkan":
        from leangrad.gpu import vulkan
        return vulkan.Backend(device)
    if name == "kompute":
        from leangrad.gpu import kompute
        return kompute.Backend(device)
    raise SystemExit(f"unknown backend {name}")


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--backend", default="vulkan", choices=["vulkan", "kompute"])
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--no-fuse", action="store_true", help="one kernel per node")
    opts = args.parse_args()

    B, n = 256, 16
    tape, loss, params = perceptron(B, n)
    dw, db = grad(tape, loss, params)
    print(f"tape: {len(tape.nodes)} nodes, the first {loss + 1} forward\n{tape.pretty()}\n")

    X = uniforms(1, B * n).reshape(B, n)
    w_true = uniforms(2, n, 2.0)
    env = {"X": X, "y": 1 / (1 + np.exp(-(X @ w_true + 0.5))), "w": uniforms(3, n, 0.1), "b": np.zeros(())}

    vals = cpu.run(tape, env)
    err_w = max_rel_err(vals[dw], numeric_grad(tape, loss, env, "w"))
    err_b = max_rel_err(vals[db], numeric_grad(tape, loss, env, "b"))
    print(f"CPU f64  loss {vals[loss]:.6f}")
    print(f"  vs central differences: dL/dw {err_w:.2e}  dL/db {err_b:.2e}  (max rel err)")

    gpu = backend(opts.backend, opts.device)
    compiled = Compiled(gpu, tape, [loss, dw, db], fuse=not opts.no_fuse)
    dispatches, barriers = compiled.program.stats()
    print(f"GPU f32  {gpu.name} on {gpu.device} (subgroups of {gpu.subgroup_size}): "
          f"{len(compiled.plan.sizes)} buffers, {dispatches} dispatches, {barriers} barriers")
    for g in compiled.plan.groups:
        print(f"  fused: {g.pretty()}")
    compiled.write(env)
    out = compiled.run()
    gpu_err = [max_rel_err(o, vals[v]) for o, v in zip(out, [loss, dw, db])]
    print(f"  loss {out[0]:.6f}; vs CPU: loss {gpu_err[0]:.2e}  dL/dw {gpu_err[1]:.2e}  "
          f"dL/db {gpu_err[2]:.2e}  (max rel err)")

    # Train: write the parameters, replay the recording, update on the host.
    steps, lr = 500, 4.0
    w, b = env["w"].copy(), env["b"].copy()
    start = time.perf_counter()
    for step in range(steps):
        compiled.write({"w": w, "b": b})
        out = compiled.run()
        if step % 100 == 0:
            print(f"step {step}: loss {out[0]:.2e}")
        w, b = w - lr * out[1], b - lr * out[2]
    ms = (time.perf_counter() - start) * 1e3 / steps
    compiled.write({"w": w, "b": b})
    print(f"step {steps}: loss {compiled.run()[0]:.2e}")
    print(f"{ms:.2e} ms/step over {steps} steps")
    print(f"learned b {float(b):.6f} (teacher 0.5), max |w - w_teacher| {max_rel_err(w, w_true):.2e}")

    ok = err_w < 1e-6 and err_b < 1e-6 and all(e < 1e-4 for e in gpu_err)
    print("gradient checks passed" if ok else "GRADIENT CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
