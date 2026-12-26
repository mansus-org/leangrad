"""The kernels in WGSL, for WebGPU (gpu/wgsl/, written by gpu/make_wgsl.py):
one for every kernel the Lean build compiles, and, where glslc and naga are
installed, what make_wgsl.py writes now.

    uv run --group test pytest tests/test_wgsl.py
"""

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu"))
import make_wgsl  # noqa: E402  (gpu/make_wgsl.py)

WGSL = ROOT / "gpu" / "wgsl"


def test_every_kernel_has_its_wgsl():
    assert sorted(k for k, _ in make_wgsl.kernels()) == sorted(f.stem for f in WGSL.glob("*.wgsl"))


def test_a_kernel_that_uses_subgroups_enables_them():
    for f in WGSL.glob("*.wgsl"):
        code = f.read_text()
        if "subgroupAdd(" in code or "subgroup_size" in code:
            assert "enable subgroups;" in code, f.name


def test_the_changes_webgpu_needs():
    source = make_wgsl.for_webgpu("layout(push_constant) uniform Push { uint m; } pc;\n"
                                  "layout(binding = 0) writeonly buffer O { float o[]; };\n"
                                  "if (subgroupElect()) o[0] = 1.0;\n#define PHASES 8\n")
    assert "binding = 15) uniform Push" in source and "writeonly" not in source
    assert "gl_SubgroupInvocationID == 0u" in source and "#define PHASES 4" in source


@pytest.mark.skipif(not (shutil.which("glslc") and shutil.which("naga")), reason="needs glslc (nix-shell) and naga")
def test_the_wgsl_is_up_to_date(tmp_path):
    make_wgsl.make(tmp_path)
    for f in WGSL.glob("*.wgsl"):
        assert (tmp_path / f.name).read_text() == f.read_text(), f"{f.name}: run gpu/make_wgsl.py"
