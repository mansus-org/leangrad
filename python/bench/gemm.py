"""Chapter 16 (docs/16-matrix-products.md): how fast are our matrix products?

C = A·B for n × n matrices, on the same GPU:
  naive       gpu/kernels/gemm_naive.comp: one thread per entry of C (float32)
  tiled       gpu/kernels/gemm.comp: 64 × 64 tiles in shared memory, 4 × 4 per thread (float32)
  torch f32   PyTorch's torch.matmul in float32 (AMD's rocBLAS / hipBLASLt)
  torch bf16  the same in bfloat16, which runs on the GPU's matrix cores
              (WMMA instructions): what training actually uses

A product does 2n³ floating-point operations (n³ multiplies, n³ adds) on 3n²
numbers, so unlike chapter 14's matrix-vector work it is compute-bound: the
number to watch is GFLOP/s, against the GPU's peak. After timing, the tiled
kernel's result is compared with numpy's, and its error printed next to its speed.

Inside nix-shell, from python/:  uv run --group bench bench/gemm.py [--device 0]
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from leangrad.gpu import vulkan
from leangrad.gpu.plan import Dispatch
from leangrad.gradcheck import max_rel_err


def seconds(run, reps: int) -> float:
    run()  # warm up (first-use compilation, caches)
    start = time.perf_counter()
    for _ in range(reps):
        run()
    return (time.perf_counter() - start) / reps


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    opts = args.parse_args()
    gpu = vulkan.Backend(opts.device)
    rng = np.random.default_rng(0)
    print(f"C = A·B, n × n, on {gpu.device}; GFLOP/s = 2n³ / time\n")
    print(f"{'n':>6} {'naive':>10} {'tiled':>10} {'torch f32':>10} {'torch bf16':>11}   "
          "max rel err (tiled vs numpy)")
    for n in opts.sizes:
        A, B = rng.standard_normal((n, n)), rng.standard_normal((n, n))
        flop = 2 * n ** 3
        row = []
        for kernel in ("matmul_naive", "matmul"):
            groups = (n * n + 63) // 64 if kernel == "matmul_naive" else ((n + 63) // 64) ** 2
            p = gpu.program([n * n, n * n, n * n], [])
            p.dispatch(Dispatch(kernel, (0, 1, 2), (n, n, n, 0), groups))
            p.finish([0])
            p.write(1, A)
            p.write(2, B)
            if kernel == "matmul_naive" and n > 2048:
                row.append(None)  # minutes per run: skip
                continue
            reps = max(1, min(50, int(2e9 / flop)))
            row.append(flop / seconds(p.run, reps) / 1e9)
            if kernel == "matmul":
                err = max_rel_err(p.read(0).reshape(n, n), A @ B)
        for dtype in (torch.float32, torch.bfloat16):
            a = torch.tensor(A, dtype=dtype, device="cuda")
            b = torch.tensor(B, dtype=dtype, device="cuda")

            def torch_run():
                torch.matmul(a, b)
                torch.cuda.synchronize()
            row.append(flop / seconds(torch_run, max(1, min(50, int(2e10 / flop)))) / 1e9)
        cells = " ".join(f"{x:10,.0f}" if x is not None else f"{'-':>10}" for x in row)
        print(f"{n:>6} {cells}   {err:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
