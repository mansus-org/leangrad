"""The chapters' exercises ("Fill in the code"; site/run.py): each one's code,
as given, fails its checks, and passes them with its answer in place. The
checks run as the page runs them: the code saved as its file in mine/, beside
the book's versions of the files saved before it.

    uv run --group site --group test pytest tests/test_exercises.py
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import run  # noqa: E402  (site/run.py)


def collected() -> dict[str, dict]:
    """Every exercise in the chapters, with the book's files saved before it."""
    found, files = {}, {}
    for doc in sorted((ROOT / "docs").glob("[0-9][0-9]-*.md")):
        text = doc.read_text()
        for m in re.finditer(r"^```python([^\n]*)\n(.*?)^```", text, re.S | re.M):
            attrs = dict(a.split("=", 1) for a in m.group(1).split() if "=" in a)
            if not attrs:
                if target := run.save_target(text[:m.start()].rstrip("\n").rsplit("\n\n", 1)[-1]):
                    files[target] = m.group(2)
                continue
            for part in ("exercise", "check", "solution"):
                if part in attrs:
                    entry = found.setdefault(attrs[part], {"doc": doc.name, "book": dict(files)})
                    entry[part] = m.group(2)
                    if "file" in attrs:
                        entry["file"] = attrs["file"]
    return found


EXERCISES = collected()


def checks(entry: dict, code: str, where: Path) -> tuple[bool, str]:
    """Run the exercise's checks against `code`: (all passed, pytest's output)."""
    (where / "mine").mkdir(parents=True)
    for path, source in entry["book"].items():
        (where / path).parent.mkdir(parents=True, exist_ok=True)
        (where / path).write_text(source)
    (where / entry["file"]).write_text(code)
    (where / "test_checks.py").write_text(entry["check"])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(where / "mine"), str(ROOT / "python" / "src")]),
           "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_checks.py"],
                          cwd=where, env=env, capture_output=True, text=True, timeout=600)
    return done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


def test_the_chapters_have_exercises():
    assert len(EXERCISES) >= 12


@pytest.mark.parametrize("name", sorted(EXERCISES))
def test_each_exercise_is_whole(name):
    entry = EXERCISES[name]
    assert {"exercise", "check", "solution", "file"} <= entry.keys(), f"{name} in {entry['doc']}"
    assert entry["file"].startswith("mine/ex_"), "an exercise's file is never one the book saves"
    assert "___" in entry["exercise"] and "___" not in entry["solution"]


@pytest.mark.parametrize("name", sorted(EXERCISES))
def test_the_answer_passes_and_the_blanks_do_not(name, tmp_path):
    entry = EXERCISES[name]
    passed, out = checks(entry, entry["solution"], tmp_path / "answer")
    assert passed, f"{name}: the answer fails its checks\n{out}"
    passed, out = checks(entry, entry["exercise"], tmp_path / "blanks")
    assert not passed, f"{name}: the code with its blanks passes its checks"
