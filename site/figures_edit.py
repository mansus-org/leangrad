"""The book editor's figures (site/edit.py): find the Python function that
draws a figure, redraw it, move its marker in the text, and start a new one.

A figure is a function in site/figures/ (make.py, diagrams.py or a part*.py
module) that returns SVG; a marker on a line of its own in a chapter places it:

    <!-- figure: name | caption -->

The functions are found by reading the modules' source (ast), not by importing
them, so a half-written function never stops the editor.
"""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
FIGURES = SITE / "figures"
MARKER = re.compile(r"^<!-- figure: (\S+) \| (.+?) -->$")
NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}


def modules() -> list[Path]:
    return [FIGURES / "make.py", FIGURES / "diagrams.py", *sorted(FIGURES.glob("part*.py"))]


def registry() -> dict[str, tuple[Path, str]]:
    """Every figure: its name, and the module and function that draw it.
    Functions register with @figure (named after the function, "_" read as
    "-"), with @figure("name"), or in a dict of names (make.py, diagrams.py,
    part3.py)."""
    found: dict[str, tuple[Path, str]] = {}
    for path in modules():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue  # being edited: its figures are found again once it parses
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict) and node.keys and all(
                    isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Name) and v.id in defined
                    for k, v in zip(node.keys, node.values)):
                for k, v in zip(node.keys, node.values):
                    found.setdefault(k.value, (path, v.id))
            elif isinstance(node, ast.FunctionDef):
                for d in node.decorator_list:
                    if isinstance(d, ast.Name) and d.id == "figure":  # @figure: named after the function
                        found[node.name.replace("_", "-")] = (path, node.name)
                    elif (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "figure" and d.args
                          and isinstance(d.args[0], ast.Constant) and isinstance(d.args[0].value, str)):
                        found[d.args[0].value] = (path, node.name)  # @figure("c08-lines")
    return found


def locate(name: str) -> tuple[Path, int, int]:
    """The module and the lines (counted from 1, decorators included) of the
    function that draws a figure. Raises KeyError for an unknown figure."""
    path, function = registry()[name]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            return path, min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno
    raise KeyError(name)


def writable(file: str) -> Path:
    """A module of site/figures/ the editor may change; anything else raises ValueError."""
    path = (REPO / file).resolve()
    if path not in [m.resolve() for m in modules()]:
        raise ValueError(f"not a figure module: {file}")
    return path


def draw(names: list[str], timeout: int = 300) -> str:
    """Redraw figures with make.py: '' if all went well, else what it printed."""
    if not names:
        return ""
    try:
        done = subprocess.run([sys.executable, str(FIGURES / "make.py"), *names], capture_output=True, text=True,
                              timeout=timeout, cwd=REPO / "python")
    except subprocess.TimeoutExpired:
        return f"make.py took more than {timeout} s"
    return "" if done.returncode == 0 else (done.stderr or done.stdout).strip()[-4000:]


def drawn_by(paths: set[Path]) -> list[str]:
    """The figures drawn by functions in these modules."""
    return sorted(n for n, (p, _) in registry().items() if p in paths)


def programs_of(chapter: Path) -> str:
    """A fingerprint of the programs a chapter prints (python/mine/), whose
    figures part*.py draws from them: they are redrawn when it changes."""
    sys.path.insert(0, str(FIGURES))
    import programs  # site/figures/programs.py
    writes = [step for step in programs.steps(chapter.read_text()) if step[0] == "write"]
    return hashlib.sha1(repr(writes).encode()).hexdigest()


def of_chapter(number: int) -> list[str]:
    """The figures part*.py draws from a chapter's programs: named cNN-…"""
    return sorted(n for n, (p, _) in registry().items() if p.name.startswith("part") and n.startswith(f"c{number:02d}-"))


# ---------------------------------------------------------------- the text

def chunks(lines: list[str]) -> list[list[int]]:
    """The chapter cut at blank lines, a code fence kept whole: each chunk as
    the indices of its lines."""
    found, current, fence = [], [], None
    for i, line in enumerate(lines):
        mark = line.lstrip()[:3]
        if mark in ("```", "~~~"):
            fence = mark if fence is None else (None if mark == fence else fence)
        if not line.strip() and fence is None:
            if current:
                found.append(current)
            current = []
        else:
            current.append(i)
    if current:
        found.append(current)
    return found


def place(lines: list[str], marker: str, first: int, last: int, where: str) -> list[str]:
    """`lines` with the marker on a line of its own before the block on lines
    first..last (counted from 1), or after it, one blank line on each side."""
    cut = first - 1 if where == "before" else last
    if where == "before" and not any(c[0] == cut for c in chunks(lines)):
        raise ValueError(f"no block starts on line {first}")
    if where == "after" and not any(c[-1] == last - 1 for c in chunks(lines)):
        raise ValueError(f"no block ends on line {last}")
    above, below = lines[:cut], lines[cut:]
    while above and not above[-1].strip():
        above.pop()
    while below and not below[0].strip():
        below.pop(0)
    return above + ["", marker] + ([""] + below if below else [""])


def move(text: str, line: int, first: int, last: int, where: str) -> str:
    """The chapter with the figure marker on `line` moved before or after the
    block on lines first..last. The rest of the chapter keeps its lines."""
    lines = text.split("\n")
    marker = lines[line - 1]
    if not MARKER.match(marker):
        raise ValueError(f"line {line} is not a figure's marker")
    if first <= line <= last:
        return text
    del lines[line - 1]
    if 1 < line <= len(lines) and not lines[line - 2].strip() and not lines[line - 1].strip():
        del lines[line - 1]  # the marker's two blank lines become one
        if first > line:
            first, last = first - 1, last - 1
    if first > line:
        first, last = first - 1, last - 1
    return "\n".join(place(lines, marker, first, last, where))


def part_of(chapter: int) -> int:
    """The part of the book a chapter is in, from docs/README.md."""
    import build
    starts = {n: title for n, (title, _) in build.introduction()[2].items()}
    title = starts[max(n for n in starts if n <= chapter)]
    return ROMAN[title.split(":")[0].removeprefix("Part ").strip()]


def module_for(chapter: int) -> Path:
    """Where a new figure of a chapter goes: its part's part*.py, started if
    the part has none yet."""
    k = part_of(chapter)
    path = FIGURES / f"part{k}.py"
    if not path.exists():
        import build
        starts = sorted(build.introduction()[2])
        here = max(n for n in starts if n <= chapter)
        later = [n for n in starts if n > here]
        end = later[0] - 1 if later else max(int(p.name[:2]) for p in (REPO / "docs").glob("[0-9][0-9]-*.md"))
        roman = next(r for r, v in ROMAN.items() if v == k)
        path.write_text(f'''"""The figures of Part {roman} (chapters {here} to {end}): each function returns
SVG, and make.py draws every one. The book editor (site/edit.py) started this
file with the part's first figure."""

from __future__ import annotations

import numpy as np  # noqa: F401

from diagrams import Fig

FIGURES: dict = {{}}


def figure(function):
    FIGURES[function.__name__.replace("_", "-")] = function
    return function
''')
    return path


def create(chapter: Path, first: int, last: int, short: str, caption: str) -> tuple[str, Path]:
    """A new figure after the block on lines first..last of a chapter: a
    function in the part's module that draws an empty frame, ready to be
    written, and its marker. Returns its name and module."""
    number = int(chapter.name[:2])
    short = short.strip().lower()
    name = short if short.startswith(f"c{number:02d}-") else f"c{number:02d}-{short}"
    if not NAME.match(name):
        raise ValueError("a figure's name is lowercase letters, digits and hyphens, like harvest-rounds")
    if name in registry() or (FIGURES / f"{name}.svg").exists():
        raise ValueError(f"there is already a figure named {name}")
    caption = " ".join(caption.split()) or "What this figure shows."
    if "-->" in caption or "|" in caption:
        raise ValueError('a caption can\'t hold "-->" or "|"')
    module = module_for(number)
    function = name.replace("-", "_")
    title = caption.replace("\\", "\\\\").replace('"', '\\"')
    module.write_text(module.read_text().rstrip("\n") + f'''


@figure
def {function}():
    f = Fig("{name}", 680, 240, "{title}")
    f.text(340, 116, "{name}: drawn by {function}() in site/figures/{module.name}", "small")
    f.text(340, 140, "Write the drawing there; saving redraws it.", "small")
    return f.svg()
''')
    lines = place(chapter.read_text().split("\n"), f"<!-- figure: {name} | {caption} -->", first, last, "after")
    chapter.write_text("\n".join(lines))
    return name, module
