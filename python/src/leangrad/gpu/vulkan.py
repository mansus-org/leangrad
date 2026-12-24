"""Chapter 11 (docs/11-a-vulkan-runtime.md): the direct Vulkan backend, the Lean engine's C
runtime (gpu/tape_vk.c, built by `lake build tape_vk` as libleangrad_vk.so)
through ctypes. Twin of LeanGrad/Gpu/Vulkan.lean.

Buffers are host-mapped (device-local when the GPU allows, as on integrated
GPUs), so writing and reading are plain numpy copies into the very buffers the
kernels use. Barriers go in only between dependency levels of the plan.

CTYPES, BRIEFLY. Python's standard `ctypes` module loads a C shared library
and calls its functions. It can't read C headers, so `_load` declares each
function's argument and return types (`argtypes`, `restype`) to match
gpu/tape_vk.h; get one wrong and the call passes garbage. Opaque C pointers
(tvk_device*, tvk_program*) are held as `c_void_p`. Arrays go in as
`(c_uint32 * n)(...)`. A buffer's memory comes out as a C float pointer,
which numpy wraps (no copy) with `np.ctypeslib.as_array`.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .backend import probe_subgroup_size
from .plan import Dispatch

LIB = os.environ.get("LEANGRAD_VK_LIB",
                     str(Path(__file__).resolve().parents[4] / ".lake" / "build" / "lib" / "libleangrad_vk.so"))


def _load() -> ctypes.CDLL:
    """Load libleangrad_vk.so and declare the C signatures of tape_vk.h."""
    try:
        lib = ctypes.CDLL(LIB)
    except OSError as e:
        raise ImportError(f"{LIB}: build it with `lake build tape_vk` inside nix-shell") from e
    u32, ptr = ctypes.c_uint32, ctypes.c_void_p
    u32s = ctypes.POINTER(u32)
    lib.tvk_last_error.restype = ctypes.c_char_p
    lib.tvk_device_open.argtypes = [u32, ctypes.POINTER(ptr)]
    lib.tvk_device_name.argtypes = [ptr]
    lib.tvk_device_name.restype = ctypes.c_char_p
    lib.tvk_device_close.argtypes = [ptr]
    lib.tvk_program_new.argtypes = [ptr, u32, u32s, ctypes.POINTER(ptr)]
    lib.tvk_program_dispatch.argtypes = [ptr, ctypes.c_char_p, u32s, u32, u32s, u32, u32s, u32]
    lib.tvk_program_run.argtypes = [ptr]
    lib.tvk_program_data.argtypes = [ptr, u32]
    lib.tvk_program_data.restype = ctypes.POINTER(ctypes.c_float)
    lib.tvk_program_stats.argtypes = [ptr, u32s, u32s]
    lib.tvk_program_free.argtypes = [ptr]
    return lib


_lib = _load()


def _check(rc: int) -> None:
    if rc:
        raise RuntimeError(_lib.tvk_last_error().decode())


def _u32s(xs) -> ctypes.Array:
    return (ctypes.c_uint32 * len(xs))(*xs)


class Backend:
    """Vulkan device `index` (as listed by `vulkaninfo --summary`), driven directly."""

    name = "vulkan"

    def __init__(self, index: int = 0) -> None:
        handle = ctypes.c_void_p()
        _check(_lib.tvk_device_open(index, ctypes.byref(handle)))
        self._handle = handle
        self._live: set[int] = set()  # handles of this device's programs not yet freed
        self.device = _lib.tvk_device_name(handle).decode()
        self.subgroup_size = probe_subgroup_size(self.program)

    def close(self) -> None:
        """Free the device, and first any program still using it. Programs
        reference their backend, so they normally die first; but objects in a
        reference cycle (at interpreter exit: a module's globals and its
        functions) are finalized in no particular order, after their weak
        references are cleared. So the backend keeps raw handles, not objects."""
        for h in list(getattr(self, "_live", ())):
            _lib.tvk_program_free(h)
        if getattr(self, "_handle", None):
            self._live.clear()
            _lib.tvk_device_close(self._handle)
            self._handle = None

    __del__ = close

    def program(self, sizes: list[int], per_run: list[int]) -> _Program:
        return _Program(self, sizes)


class _Program:
    def __init__(self, backend: Backend, sizes: list[int]) -> None:
        self._backend = backend  # keeps the device alive while this program exists
        handle = ctypes.c_void_p()
        _check(_lib.tvk_program_new(backend._handle, len(sizes), _u32s(sizes), ctypes.byref(handle)))
        self._handle = handle
        backend._live.add(handle.value)
        self._views = [np.ctypeslib.as_array(_lib.tvk_program_data(handle, i), shape=(s,))
                       for i, s in enumerate(sizes)]

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and h.value in self._backend._live:  # else the backend freed it
            self._backend._live.discard(h.value)
            _lib.tvk_program_free(h)
        self._handle = None

    __del__ = close

    def dispatch(self, d: Dispatch) -> None:
        _check(_lib.tvk_program_dispatch(self._handle, d.kernel.encode(), _u32s(d.spec), len(d.spec),
                                         _u32s(d.buffers), len(d.buffers), _u32s(d.push), d.groups))

    def finish(self, outputs: list[int]) -> None:
        pass  # host-mapped: nothing to download

    def write(self, i: int, x: np.ndarray) -> None:
        self._views[i][:] = np.asarray(x, dtype=np.float32).ravel()

    def read(self, i: int) -> np.ndarray:
        return self._views[i].astype(np.float64)

    def run(self) -> None:
        _check(_lib.tvk_program_run(self._handle))

    def stats(self) -> tuple[int, int]:
        dispatches, barriers = ctypes.c_uint32(), ctypes.c_uint32()
        _lib.tvk_program_stats(self._handle, ctypes.byref(dispatches), ctypes.byref(barriers))
        return dispatches.value, barriers.value
