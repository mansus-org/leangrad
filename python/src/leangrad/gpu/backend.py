"""Chapters 11 and 13 (docs/): handing a plan to a GPU API, and running it.
Twin of LeanGrad/Gpu/Backend.lean.

plan.py decides WHAT to run. A *backend* is one GPU through one API, and
implements two small duck-typed interfaces (any class with these methods works):

  Backend   .name, .device, .subgroup_size, .program(sizes, per_run) -> Program
            two of them: vulkan.Backend (our C runtime) and kompute.Backend
  Program   one recording in progress: buffers plus the dispatches recorded
            so far, with .dispatch(d), .finish(outputs), .write(i, x),
            .read(i), .run(), .stats()

`Compiled` records a plan once, so each training step only replays it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from ..tape import Tape, Var
from .plan import Dispatch, plan


def probe_subgroup_size(program: Callable[[list[int], list[int]], object]) -> int:
    """The subgroup size this device runs our kernels with: run the `probe`
    kernel and read it back. (A driver may run kernels with a size other than
    the one it reports as its default; this is the one the kernels see.) Each
    backend calls this once when it opens its device."""
    p = program([1], [])
    p.dispatch(Dispatch("probe", (0,), (0, 0, 0, 0), 1))
    p.finish([0])
    p.run()
    return int(p.read(0)[0])


class Compiled:
    """A tape recorded on a backend (`vulkan.Backend` or `kompute.Backend`).

    Plan the tape for this backend's device and record it, once. Afterwards
    each training step is: `write` the new parameters, `run`."""

    def __init__(self, backend, tape: Tape, outputs: list[Var], fuse: bool = True) -> None:
        self.tape, self.outputs = tape, list(outputs)
        self.plan = plan(tape, self.outputs, fuse, backend.subgroup_size)
        params = [i for i, node in enumerate(tape.nodes) if node.op == "param"]
        self.program = backend.program(self.plan.sizes, params)
        for d in self.plan.dispatches:
            self.program.dispatch(d)
        self.program.finish(self.outputs)

    def write(self, env: Mapping[str, np.ndarray]) -> None:
        """Set the leaves named in `env`; the other leaves keep their values."""
        for i, node in enumerate(self.tape.nodes):
            if node.op in ("input", "param") and node.name in env:
                self.program.write(i, env[node.name])

    def run(self) -> list[np.ndarray]:
        """Replay the recording and read back the outputs, in the order given."""
        self.program.run()
        return [self.program.read(v).reshape(self.tape.nodes[v].shape) for v in self.outputs]
