"""The programs the chapters have you type (python/mine/), read out of docs/.

A ```python block after a sentence that names python/mine/<file>.py is that
file's text from there on; a ``` block that starts with `$ uv run mine/<file>.py`
is a run of it, followed by what it prints. python/tests/test_programs.py runs
every run; figures load the programs from here, so a drawing shows what the
printed program computes.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"^```(\w*)\n(.*?)^```$", re.M | re.S)


def steps(text: str):
    """("write", file, code) and ("run", file, args, printed) in reading order."""
    for m in BLOCK.finditer(text):
        language, body = m.group(1), m.group(2)
        before = text[max(0, m.start() - 400):m.start()]
        if language == "python" and (named := re.findall(r"python/mine/([\w/]+\.py)", before)):
            yield "write", named[-1], body
        elif language == "" and body.startswith("$ uv run"):
            for run in re.split(r"^(?=\$ )", body, flags=re.M):
                head, _, out = run.partition("\n")
                if found := re.match(r"\$ uv run (?:--[\w-]+ \S+ )*mine/([\w/]+\.py)(.*)$", head):
                    yield "run", found.group(1), found.group(2).split(), out.rstrip("\n")


def chapters() -> list[tuple[int, list]]:
    return [(int(path.name[:2]), list(steps(path.read_text())))
            for path in sorted((ROOT / "docs").glob("[0-9][0-9]-*.md"))]


def files(upto: int | None = None) -> dict[str, str]:
    """python/mine/ as a reader has it at the end of chapter `upto`, or of the book."""
    found = {}
    for number, chapter in chapters():
        if upto is not None and number > upto:
            break
        found |= {step[1]: step[2] for step in chapter if step[0] == "write"}
    return found


def write(folder: Path, upto: int | None = None) -> None:
    for name, code in files(upto).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(code)


def load(name: str, upto: int | None = None):
    """python/mine/<name> as a module, as it stands at the end of chapter
    `upto`. Its `if __name__ == "__main__":` block does not run."""
    folder = Path(tempfile.mkdtemp(prefix="mine-"))
    write(folder, upto)
    sys.path[:0] = [str(folder), str(ROOT / "python" / "src")]
    spec = importlib.util.spec_from_file_location(Path(name).stem, folder / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
