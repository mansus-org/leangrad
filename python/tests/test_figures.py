"""The book editor's figures (site/figures_edit.py): every figure's function
can be found, a figure's marker moves without touching the rest of the
chapter, and a new figure starts as a function that draws.

    uv run --group site --group test pytest tests/test_figures.py
"""

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
pytest.importorskip("markdown_it")  # the site group: figures_edit asks build for the parts
import figures_edit  # noqa: E402

CHAPTER = """# 9. A chapter

First paragraph,
two lines.

<!-- figure: c09-thing | A thing -->

Second paragraph.

```python
x = 1

y = 2
```

## A section

Last paragraph.
"""


def test_every_marker_names_a_function_that_draws_it():
    known = figures_edit.registry()
    for path in sorted((ROOT / "docs").glob("[0-9][0-9]-*.md")):
        for line in path.read_text().split("\n"):
            m = figures_edit.MARKER.match(line)
            if m:
                assert m.group(1) in known, f"{path.name}: no function draws {m.group(1)}"
                module, first, last = figures_edit.locate(m.group(1))
                source = module.read_text().split("\n")[first - 1:last]
                assert source[0].startswith(("@figure", "def ")) and any("return" in s for s in source), m.group(1)
                assert (ROOT / "site" / "figures" / f"{m.group(1)}.svg").exists(), m.group(1)


def test_a_figure_moves_and_the_rest_stays():
    out = figures_edit.move(CHAPTER, 6, 8, 8, "after")  # below "Second paragraph."
    assert out == CHAPTER.replace("<!-- figure: c09-thing | A thing -->\n\n", "").replace(
        "Second paragraph.\n", "Second paragraph.\n\n<!-- figure: c09-thing | A thing -->\n")
    out = figures_edit.move(CHAPTER, 6, 18, 18, "before")  # past the code, with its blank line, to the last section
    assert out.split("\n")[13:18] == ["## A section", "", "<!-- figure: c09-thing | A thing -->", "", "Last paragraph."]
    assert "x = 1\n\ny = 2" in out
    up = figures_edit.move(CHAPTER, 6, 3, 4, "before")
    assert up.split("\n")[:5] == ["# 9. A chapter", "", "<!-- figure: c09-thing | A thing -->", "", "First paragraph,"]
    with pytest.raises(ValueError):
        figures_edit.move(CHAPTER, 3, 8, 8, "after")  # line 3 is text, not a marker
    with pytest.raises(ValueError):
        figures_edit.move(CHAPTER, 6, 13, 13, "before")  # no block starts inside the code block


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """site/figures/ and one chapter, copied: the tests change the copies."""
    figures = tmp_path / "site" / "figures"
    shutil.copytree(ROOT / "site" / "figures", figures, ignore=shutil.ignore_patterns("*.svg", "__pycache__"))
    monkeypatch.setattr(figures_edit, "FIGURES", figures)
    chapter = tmp_path / "28-self-distillation.md"
    shutil.copy(ROOT / "docs" / "28-self-distillation.md", chapter)
    return figures, chapter


def test_a_new_figure_is_a_function_that_draws(copy):
    figures, chapter = copy
    before = chapter.read_text().split("\n")
    first = next(i for i, line in enumerate(before) if line.startswith("Qwen2.5-0.5B-Instruct answers")) + 1
    last = first + next(i for i, line in enumerate(before[first - 1:]) if not line.strip()) - 1
    name, module = figures_edit.create(chapter, first, last, "harvest", "Problems solved at least once, round by round")
    assert name == "c28-harvest" and module.name == "part4.py"  # chapter 28 is in Part IV, which had no module yet
    assert "def c28_harvest():" in module.read_text() and name in figures_edit.registry()
    after = chapter.read_text().split("\n")
    assert after[last + 1] == "<!-- figure: c28-harvest | Problems solved at least once, round by round -->"
    assert after[:last] == before[:last] and after[last + 3:] == before[last + 1:]  # nothing else moved
    assert figures_edit.draw([name]) == ""
    assert (figures / "c28-harvest.svg").read_text().startswith("<svg")
    with pytest.raises(ValueError, match="already"):
        figures_edit.create(chapter, first, last, "harvest", "Again")
    with pytest.raises(ValueError, match="lowercase"):
        figures_edit.create(chapter, first, last, "Not A Name", "")


def test_redrawing_gives_the_same_figures(copy):
    figures, _ = copy
    names = ["neuron", "gain", "tape"]
    assert figures_edit.draw(names) == ""
    for name in names:
        assert (figures / f"{name}.svg").read_text() == (ROOT / "site" / "figures" / f"{name}.svg").read_text(), name


def test_only_figure_modules_are_written():
    assert figures_edit.writable("site/figures/part1.py").name == "part1.py"
    for wrong in ("site/build.py", "site/figures/programs.py", "../x.py"):
        with pytest.raises(ValueError):
            figures_edit.writable(wrong)
