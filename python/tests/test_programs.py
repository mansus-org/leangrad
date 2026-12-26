"""The programs the chapters have you type (python/mine/) print what the book prints.

Each chapter is replayed in order (site/figures/programs.py reads the programs
and their runs out of docs/): files carry over from chapter to chapter, as they
do in a reader's python/mine/, and every `$ uv run mine/<file>.py` must print
the lines under it. Numbers may differ by rounding, which moves with the CPU:
in float64's last digits, or below 1e-11.
"""

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site" / "figures"))
import programs  # noqa: E402

# Runs that cannot match here, and why: by file, or by file and arguments.
SKIP = {
    "speed.py": "prints timings, which vary (chapter 14)",
    "stride.py": "prints timings, which vary (chapter 14)",
    ("xor.py",): "needs the tanh that chapter 7 has you add to leangrad",
    "copycat.py": "a training run: its losses move with the CPU's rounding",
    "adam.py": "training runs: their losses move with the CPU's rounding",
    "mycheck.py": "its small steps print rounding error, which moves with the CPU (chapter 6)",
    "tests.py": "MBPP's task 123 takes 4.9 of its 5 seconds, so whether it passes depends on the machine (chapter 27)",
}
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")
NEEDS_GPU = re.compile(r"^\s*(from leangrad\.gpu|import kp|from leangrad import .*vulkan|import torch)", re.M)


def runs():
    files, found = {}, []
    for number, chapter in programs.chapters():
        for step in chapter:
            if step[0] == "write":
                files[step[1]] = step[2]
            else:
                found.append(pytest.param(dict(files), *step[1:], id=f"{number:02d}-{step[1]}"))
    return found


def same(got: str, want: str) -> bool:
    if NUMBER.split(got.rstrip()) != NUMBER.split(want.rstrip()):
        return False
    return all(math.isclose(float(a.replace(",", "")), float(b.replace(",", "")), rel_tol=1e-9, abs_tol=1e-11)
               for a, b in zip(NUMBER.findall(got), NUMBER.findall(want)))


@pytest.mark.parametrize("files, name, args, printed", runs())
def test_program(files, name, args, printed, tmp_path):
    if reason := SKIP.get(name) or SKIP.get((name, *args)):
        pytest.skip(reason)
    if name not in files:
        pytest.skip(f"{name} is not printed in the book")
    if NEEDS_GPU.search(files[name]):
        pytest.skip("needs the GPU")
    for path, code in files.items():
        (tmp_path / "python" / "mine" / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "python" / "mine" / path).write_text(code)
    (tmp_path / "docs").symlink_to(ROOT / "docs")  # programs run from python/, as in the book
    (tmp_path / "python" / "llm").symlink_to(ROOT / "python" / "llm")  # chapter 27 imports judge.py from it
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python" / "src")}
    done = subprocess.run([sys.executable, f"mine/{name}", *args], cwd=tmp_path / "python", env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    got, want = done.stdout.rstrip("\n").split("\n"), printed.split("\n")
    assert len(got) == len(want) and all(map(same, got, want)), done.stdout
