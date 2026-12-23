"""Chapter 14 (docs/14-measuring.md): our tape autodiff against PyTorch on the GPU,
with 512 MiB of data.

One training step of the perceptron  L = mean((sigmoid(X.w + b) - y)^2):
forward, backward (dL/dw, dL/db) and an SGD update, with X : [B, n] float32
(512 MiB) resident on the GPU. Every engine finishes each step before the next
(our engines read the gradients back; PyTorch synchronizes). Before anything is
timed, each engine's gradients must match PyTorch's.

The step is memory-bound: X is far bigger than everything else, so time is
set by how many times X crosses the memory bus. PyTorch and our unfused plan
read it twice (X.w forward, X^T g backward); the fused plan reads it once.

Inside nix-shell, from python/:
    uv run --group bench bench/perceptron.py [--device N] [--steps S] [--no-lean]
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from leangrad import Tape, grad
from leangrad.gpu.backend import Compiled
from leangrad.gradcheck import max_rel_err

ROOT = Path(__file__).resolve().parents[2]


def perceptron(B: int, n: int) -> tuple[Tape, int, list[int]]:
    t = Tape()
    X, y = t.input("X", (B, n)), t.input("y", (B,))
    w, b = t.param("w", (n,)), t.param("b", ())
    d = t.sub(t.sigmoid(t.add(t.matvec(X, w), t.expand(b, (B,)))), y)
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    return t, loss, [w, b]


def ours(backend, X, y, w0, lr, fuse=True):
    """(gradients at w0, one training step) for a leangrad backend."""
    tape, loss, params = perceptron(*X.shape)
    dw, db = grad(tape, loss, params)
    compiled = Compiled(backend, tape, [loss, dw, db], fuse=fuse)
    compiled.write({"X": X, "y": y})
    state = {"w": w0.astype(np.float64), "b": np.zeros(())}

    def grads():
        compiled.write(state)
        loss_, dw_, db_ = compiled.run()
        return float(loss_), dw_, float(db_)

    def step():
        compiled.write(state)
        _, dw_, db_ = compiled.run()
        state["w"] = state["w"] - lr * dw_
        state["b"] = state["b"] - lr * db_

    dispatches, barriers = compiled.program.stats()
    return grads, step, f"{dispatches} dispatches, {barriers} barriers"


def pytorch(X, y, w0, lr, compile=False):
    """(gradients at w0, one training step) for PyTorch on the GPU."""
    Xt, yt = torch.from_numpy(X).cuda(), torch.from_numpy(y).cuda()
    w = torch.tensor(w0, device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)

    def loss_fn(w, b):
        return ((torch.sigmoid(Xt @ w + b) - yt) ** 2).mean()

    f = torch.compile(loss_fn) if compile else loss_fn

    def grads():
        loss = f(w, b)
        loss.backward()
        out = loss.item(), w.grad.double().cpu().numpy(), b.grad.item()
        w.grad = b.grad = None
        return out

    def step():
        f(w, b).backward()
        with torch.no_grad():
            w.sub_(lr * w.grad)
            b.sub_(lr * b.grad)
        w.grad = b.grad = None
        torch.cuda.synchronize()

    return grads, step, ""


def ms_per_step(step, steps: int, warmup: int = 5) -> float:
    for _ in range(warmup):
        step()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    return (time.perf_counter() - start) * 1e3 / steps


def lean(backend: str, device: int, B: int, n: int, steps: int, fuse: bool = True) -> float:
    """ms/step of the Lean executable (it runs its own GPU-vs-CPU check first)."""
    r = subprocess.run(["lake", "exe", "perceptron", f"--backend={backend}", f"--device={device}",
                        f"--fuse={'on' if fuse else 'off'}", f"--batch={B}", f"--features={n}",
                        f"--steps={steps}"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"lake exe perceptron failed:\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    return float(re.search(r"(\S+) ms/step", r.stdout).group(1))


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0, help="Vulkan device for leangrad")
    args.add_argument("--batch", type=int, default=131072)
    args.add_argument("--features", type=int, default=1024)
    args.add_argument("--steps", type=int, default=50)
    args.add_argument("--no-lean", action="store_true", help="skip the Lean executable")
    opts = args.parse_args()

    B, n, lr = opts.batch, opts.features, 0.5
    rng = np.random.default_rng(0)
    X = rng.random((B, n), dtype=np.float32) * 2 - 1
    w_true = rng.random(n, dtype=np.float32) * 4 - 2
    with np.errstate(over="ignore"):  # exp(-z) overflows to inf where sigmoid(z) is 0
        y = (1 / (1 + np.exp(-(X @ w_true + 0.5)))).astype(np.float32)
    w0 = (rng.random(n, dtype=np.float32) * 0.2 - 0.1).astype(np.float32)
    print(f"X: {B} x {n} float32 = {X.nbytes / 2**20:.0f} MiB; torch {torch.__version__} "
          f"on {torch.cuda.get_device_name(0)}\n")

    from leangrad.gpu import kompute, vulkan

    # name: (make, passes over X)
    engines = {
        "torch eager": (lambda: pytorch(X, y, w0, lr), 2),
        "torch.compile": (lambda: pytorch(X, y, w0, lr, compile=True), 2),
        "leangrad vulkan, unfused (Py)": (lambda: ours(vulkan.Backend(opts.device), X, y, w0, lr, False), 2),
        "leangrad vulkan, fused (Py)": (lambda: ours(vulkan.Backend(opts.device), X, y, w0, lr), 1),
        "leangrad kompute, fused (Py)": (lambda: ours(kompute.Backend(opts.device), X, y, w0, lr), 1),
    }
    reference = None
    rows = []
    for name, (make, reads) in engines.items():
        try:
            grads, step, note = make()
            loss, dw, db = grads()
        except Exception as e:  # noqa: BLE001 - report and keep benchmarking the rest
            rows.append((name, reads, None, f"failed: {type(e).__name__}: {str(e).splitlines()[0][:80]}"))
            continue
        if reference is None:
            reference = (loss, dw, db)
        err = max(max_rel_err(loss, reference[0]), max_rel_err(dw, reference[1]), max_rel_err(db, reference[2]))
        if err > 1e-4:
            rows.append((name, reads, None, f"gradients disagree with torch eager (max rel err {err:.1e})"))
            continue
        rows.append((name, reads, ms_per_step(step, opts.steps), f"grads vs torch {err:.1e}; {note}".rstrip("; ")))
        del grads, step
        torch.cuda.empty_cache()

    if not opts.no_lean:
        for backend, fuse in (("vulkan", False), ("vulkan", True), ("kompute", True)):
            name = f"leangrad {backend}, {'fused' if fuse else 'unfused'} (Lean)"
            try:
                rows.append((name, 1 if fuse else 2, lean(backend, opts.device, B, n, opts.steps, fuse),
                             "own GPU-vs-CPU check passed"))
            except Exception as e:  # noqa: BLE001
                rows.append((name, 1 if fuse else 2, None, f"failed: {str(e).splitlines()[0][:80]}"))

    print(f"{'engine':32} {'ms/step':>8} {'X reads':>7} {'GB/s':>6}  notes")
    for name, reads, ms, note in rows:
        timing = f"{ms:8.2f} {reads:7} {reads * X.nbytes / ms / 1e6:6.0f}" if ms else f"{'-':>8} {reads:7} {'-':>6}"
        print(f"{name:32} {timing}  {note}")
    print("\nGB/s = X reads x 512 MiB / time: the memory traffic that sets the pace "
          "(everything else is under 1% of it).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
