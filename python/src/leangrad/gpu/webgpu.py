"""Chapter 11 (docs/11-a-vulkan-runtime.md), in a browser: the backend for
WebGPU, the web's GPU API, beside vulkan.py and kompute.py. It runs in
Pyodide (the book's pages run Python with it), where Python reaches the
browser's WebGPU through the `js` module, and waits for the GPU with
pyodide.ffi.run_sync (JSPI, which Chrome and Edge have).

WebGPU's terms are close to Vulkan's: an adapter (a physical device) and a
device, buffers, a compute pipeline per kernel, made from WGSL (gpu/wgsl/,
which gpu/make_wgsl.py writes from the same GLSL as the SPIR-V), a bind group
that attaches buffers to the kernel's bindings (a descriptor set), and a
command encoder whose compute pass records the dispatches. Two differences
show here. WebGPU has no push constants, so each dispatch gets a small
uniform buffer at binding 15 with its m, n, k, u. And WebGPU orders the
dispatches of a pass by itself, so there are no barriers to record.

In the book's pages, `from leangrad.gpu import vulkan` gives this module, so
the book's GPU programs run unchanged on the reader's GPU.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path

import numpy as np

try:
    import js
    from pyodide.ffi import can_run_sync, jsnull, run_sync, to_js
except ImportError as e:  # pragma: no cover
    raise ImportError("the WebGPU backend runs in a browser, in Pyodide (the book's pages)") from e

from .backend import probe_subgroup_size
from .plan import Dispatch

WGSL_DIR = (Path(os.environ["LEANGRAD_WGSL_DIR"]) if "LEANGRAD_WGSL_DIR" in os.environ  # the book's pages set it
            else Path(__file__).resolve().parents[4] / "gpu" / "wgsl")


def _js(value):
    """A Python dict or list as the JavaScript object WebGPU expects."""
    return to_js(value, dict_converter=js.Object.fromEntries)


@functools.cache
def _gpu():
    """The adapter and device, opened once: (device, its name)."""
    if not can_run_sync():
        raise RuntimeError("waiting for the GPU needs JSPI, which this browser lacks (Chrome and Edge have it)")
    if not hasattr(js.navigator, "gpu"):
        raise RuntimeError("this browser has no WebGPU")
    adapter = run_sync(js.navigator.gpu.requestAdapter(_js({"powerPreference": "high-performance"})))
    if adapter is None or adapter is jsnull:
        raise RuntimeError("WebGPU found no GPU")
    if not adapter.features.has("subgroups"):
        raise RuntimeError("this GPU's WebGPU has no subgroups, which the kernels use")
    limits = {k: getattr(adapter.limits, k) for k in (  # all the GPU has: segsum runs 512 threads a workgroup
        "maxStorageBufferBindingSize", "maxBufferSize", "maxComputeInvocationsPerWorkgroup",
        "maxComputeWorkgroupSizeX", "maxComputeWorkgroupStorageSize", "maxStorageBuffersPerShaderStage")}
    device = run_sync(adapter.requestDevice(_js({"requiredFeatures": ["subgroups"], "requiredLimits": limits})))
    info = adapter.info
    name = info.description or " ".join(x for x in (info.vendor, info.architecture) if x) or "a GPU"
    return device, f"{name} (WebGPU)"


@functools.cache
def _shader(kernel: str):
    """A kernel's WGSL: (module, {binding: buffer type}, {constant id: WGSL type})."""
    code = (WGSL_DIR / f"{kernel}.wgsl").read_text()
    kinds = {"uniform": "uniform", "storage": "read-only-storage", "storage, read_write": "storage"}
    bindings = {int(b): kinds[space] for b, space in re.findall(r"@group\(0\) @binding\((\d+)\)\s*var<([\w, ]+)>", code)}
    overrides = {int(i): t for i, t in re.findall(r"@id\((\d+)\) override \w+: (\w+)", code)}
    return _gpu()[0].createShaderModule(_js({"code": code})), bindings, overrides


@functools.cache
def _pipeline(kernel: str, spec: tuple[int, ...]):
    """A kernel's compute pipeline, with its specialization constants (rowfused's
    program: words, and floats as their bits) as WGSL overrides."""
    device = _gpu()[0]
    module, bindings, overrides = _shader(kernel)
    layout = device.createBindGroupLayout(_js({"entries": [
        {"binding": b, "visibility": js.GPUShaderStage.COMPUTE, "buffer": {"type": t}} for b, t in sorted(bindings.items())]}))
    constants = {str(i): float(np.uint32(w).view(np.float32)) if overrides[i] == "f32" else int(w)
                 for i, w in enumerate(spec) if i in overrides}
    pipeline = run_sync(device.createComputePipelineAsync(_js({  # async: a bad kernel is an error here, not wrong numbers
        "layout": device.createPipelineLayout(_js({"bindGroupLayouts": [layout]})),
        "compute": {"module": module, "entryPoint": "main", "constants": constants}})))
    return pipeline, layout, bindings


class Backend:
    """The browser's GPU, through WebGPU. `index` is there to match the other
    backends: the browser picks the GPU."""

    name = "webgpu"

    def __init__(self, index: int = 0) -> None:
        self.gpu, self.device = _gpu()
        self.subgroup_size = probe_subgroup_size(self.program)

    def program(self, sizes: list[int], per_run: list[int]) -> _Program:
        return _Program(self.gpu, sizes, per_run)


class _Program:
    def __init__(self, gpu, sizes: list[int], per_run: list[int]) -> None:
        self.gpu, self.sizes = gpu, list(sizes)
        usage = js.GPUBufferUsage
        self.buffers = [self._buffer(s, usage.STORAGE | usage.COPY_SRC | usage.COPY_DST) for s in sizes]
        self.per_run, self.latest = set(per_run), {}  # parameters: uploaded at the start of every run
        self.steps, self.staging = [], {}             # (pipeline, bind group, workgroups); outputs' read-back buffers

    def _buffer(self, floats: int, usage: int):
        return self.gpu.createBuffer(_js({"size": max(4 * floats, 16), "usage": usage}))

    def dispatch(self, d: Dispatch) -> None:
        pipeline, layout, bindings = _pipeline(d.kernel, tuple(d.spec))
        push = self._buffer(4, js.GPUBufferUsage.UNIFORM | js.GPUBufferUsage.COPY_DST)
        self.gpu.queue.writeBuffer(push, 0, to_js(np.array(d.push, dtype=np.uint32).tobytes()))
        entries = [{"binding": 15, "resource": {"buffer": push}}] if 15 in bindings else []
        entries += [{"binding": i, "resource": {"buffer": self.buffers[b]}} for i, b in enumerate(d.buffers) if i in bindings]
        self.steps.append((pipeline, self.gpu.createBindGroup(_js({"layout": layout, "entries": entries})), d.groups))

    def finish(self, outputs: list[int]) -> None:
        usage = js.GPUBufferUsage
        self.staging = {v: self._buffer(self.sizes[v], usage.COPY_DST | usage.MAP_READ) for v in outputs}

    def write(self, i: int, x: np.ndarray) -> None:
        data = np.asarray(x, dtype=np.float32).ravel()
        if i in self.per_run:
            self.latest[i] = data
        else:
            self.gpu.queue.writeBuffer(self.buffers[i], 0, to_js(data.tobytes()))

    def run(self) -> None:
        for i, data in self.latest.items():
            self.gpu.queue.writeBuffer(self.buffers[i], 0, to_js(data.tobytes()))
        encoder = self.gpu.createCommandEncoder()
        compute = encoder.beginComputePass()
        for pipeline, group, groups in self.steps:   # one pass: WebGPU orders the dispatches
            compute.setPipeline(pipeline)
            compute.setBindGroup(0, group)
            compute.dispatchWorkgroups(groups)
        compute.end()
        for v, staging in self.staging.items():       # the outputs, copied out in the same submission
            encoder.copyBufferToBuffer(self.buffers[v], 0, staging, 0, max(4 * self.sizes[v], 16))
        self.gpu.queue.submit(_js([encoder.finish()]))

    def read(self, i: int) -> np.ndarray:
        staging = self.staging.get(i)
        if staging is None:                            # not an output: copy it out now
            usage = js.GPUBufferUsage
            staging = self._buffer(self.sizes[i], usage.COPY_DST | usage.MAP_READ)
            encoder = self.gpu.createCommandEncoder()
            encoder.copyBufferToBuffer(self.buffers[i], 0, staging, 0, max(4 * self.sizes[i], 16))
            self.gpu.queue.submit(_js([encoder.finish()]))
        run_sync(staging.mapAsync(js.GPUMapMode.READ))  # wait for the GPU, then read
        data = np.frombuffer(staging.getMappedRange().to_bytes(), dtype=np.float32)[:self.sizes[i]].astype(np.float64)
        staging.unmap()
        return data

    def stats(self) -> tuple[int, int]:
        """Dispatches and barriers recorded: WebGPU records no barriers, it orders a pass itself."""
        return len(self.steps), 0
