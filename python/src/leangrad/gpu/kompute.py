"""Chapter 11 (docs/11-a-vulkan-runtime.md): the Kompute backend (`kp`), for comparison with
the direct one (vulkan.py). Twin of LeanGrad/Gpu/Kompute.lean.

Kompute (github.com/KomputeProject/kompute) is a C++ library that wraps
Vulkan compute; `kp` is its Python module, built by our Nix shell (it carries a
patch, see nix/kompute.nix). In its terms every buffer is a kp.Tensor (device
memory plus a host "staging" copy that must be synced explicitly), and a
recording is a kp.Sequence with a barrier after every dispatch.

The kernels are the same SPIR-V files the Lean build compiles from
gpu/kernels/ (`lake build spirv`, or any target that needs it).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

try:
    import kp
except ImportError as e:  # pragma: no cover
    raise ImportError("`kp` (Kompute) comes from the Nix shell: run inside `nix-shell`") from e

from .backend import probe_subgroup_size
from .plan import Dispatch

SPIRV_DIR = Path(os.environ.get("LEANGRAD_SPIRV_DIR",
                                Path(__file__).resolve().parents[4] / ".lake" / "build" / "gpu"))


@functools.cache
def spirv(kernel: str) -> bytes:
    """A kernel's SPIR-V, as compiled by the Lean build (lakefile.lean, `spirv`)."""
    path = SPIRV_DIR / f"{kernel}.spv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: build the kernels with `lake build spirv` inside nix-shell")
    return path.read_bytes()


class Backend:
    """Vulkan device `index` through Kompute. `per_run` buffers (parameters) are
    uploaded at the start of every run; the others as soon as they are written."""

    name = "kompute"

    def __init__(self, index: int = 0) -> None:
        self.mgr = kp.Manager(index)
        self.device = self.mgr.get_device_properties()["device_name"]
        self.subgroup_size = probe_subgroup_size(self.program)

    def program(self, sizes: list[int], per_run: list[int]) -> _Program:
        return _Program(self.mgr, sizes, per_run)


class _Program:
    def __init__(self, mgr: kp.Manager, sizes: list[int], per_run: list[int]) -> None:
        self.mgr = mgr
        # at least one float per tensor: Kompute has no empty tensors
        self.tensors = [mgr.tensor(np.zeros(max(s, 1), dtype=np.float32)) for s in sizes]
        self.per_run = set(per_run)
        self.seq = mgr.sequence()
        if per_run:
            self.seq.record(kp.OpTensorSyncDevice([self.tensors[i] for i in per_run]))
        self.recorded = 0

    def dispatch(self, d: Dispatch) -> None:
        ts = [self.tensors[b] for b in d.buffers]
        algo = self.mgr.algorithm(ts, spirv(d.kernel), (d.groups, 1, 1), np.array(d.spec, dtype=np.uint32),
                                  np.array(d.push, dtype=np.uint32))
        self.seq.record(kp.OpAlgoDispatch(algo))
        # Kompute's dispatch only waits for transfers: order later dispatches
        # after this output (OpMemoryBarrier is exposed by our kp patch).
        self.seq.record(kp.OpMemoryBarrier([ts[0]]))
        self.recorded += 1

    def finish(self, outputs: list[int]) -> None:
        self.seq.record(kp.OpTensorSyncLocal([self.tensors[v] for v in outputs]))

    def write(self, i: int, x: np.ndarray) -> None:
        self.tensors[i].data()[:] = np.asarray(x, dtype=np.float32).ravel()
        if i not in self.per_run:
            self.mgr.sequence().eval(kp.OpTensorSyncDevice([self.tensors[i]]))

    def read(self, i: int) -> np.ndarray:
        return self.tensors[i].data().astype(np.float64)

    def run(self) -> None:
        self.seq.eval()

    def stats(self) -> tuple[int, int]:
        return self.recorded, self.recorded
