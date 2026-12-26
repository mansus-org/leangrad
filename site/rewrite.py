"""Rewriting the book section by section: what the book editor's rewrite view
(site/edit.py, /__rewrite/) knows.

A chapter's sections are its opening (the text under its title) and one per
`## ` heading. Each is compared with the same section in the version the
rewrite started from, the baseline, and counts as done once marked so.
docs/rewrite.toml keeps the baseline and the done marks; commit it with the
text, so the progress travels with the book.
"""

from __future__ import annotations

import difflib
import html
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
DOCS = REPO / "docs"
STATE = DOCS / "rewrite.toml"
WORD = re.compile(r"\w+")


@dataclass
class Section:
    index: int
    heading: str  # "Opening" for the text under the chapter's title
    slug: str  # "" for the opening
    first: int  # its lines in the file, counted from 1
    last: int
    text: str

    @property
    def words(self) -> int:
        return len(WORD.findall(self.text))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def sections(text: str) -> list[Section]:
    """A chapter's sections, without the title line. A `## ` line inside a
    code fence is code, not a heading. Each section's lines end at its last
    non-blank line, so the blank lines between sections stay put."""
    lines = text.split("\n")
    starts, fence = [], None
    for i, line in enumerate(lines[1:], start=1):
        mark = line.lstrip()[:3]
        if mark in ("```", "~~~"):
            fence = mark if fence is None else (None if mark == fence else fence)
        elif fence is None and line.startswith("## "):
            starts.append(i)
    found = []
    for k, start in enumerate([1] + starts):
        end = (starts + [len(lines)])[k] - 1 if k else (starts[0] - 1 if starts else len(lines) - 1)
        while end >= start and not lines[end].strip():
            end -= 1
        if k == 0:
            while start <= end and not lines[start].strip():
                start += 1
            if start > end:
                continue  # no opening text
        heading = lines[start][3:].strip() if k else "Opening"
        found.append(Section(len(found), heading, slug(heading) if k else "", start + 1, end + 1,
                             "\n".join(lines[start:end + 1])))
    return found


def chapters() -> list[Path]:
    return sorted(DOCS.glob("[0-9][0-9]-*.md"))


# ---------------------------------------------------------------- versions

def git(*args: str) -> str | None:
    done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


_shown: dict[tuple[str, str], str | None] = {}


def commit_of(ref: str) -> str:
    return (git("rev-parse", "--verify", "--quiet", ref + "^{commit}") or "").strip()


def version(ref: str, file: Path, commit: str = "") -> str | None:
    """The file as it was at a commit (or `commit`, if resolved already), or None if it didn't exist there."""
    commit = commit or commit_of(ref)
    if not commit:
        return None
    key = (commit, file.relative_to(REPO).as_posix())
    if key not in _shown:
        _shown[key] = git("show", f"{commit}:{key[1]}")
    return _shown[key]


def match(current: Section, now: list[Section], then: list[Section]) -> Section | None:
    """The section of an older version that `current` rewrites: the one with the
    same heading, or else the one in the same place, if its heading is gone."""
    for s in then:
        if s.slug == current.slug:
            return s
    headings = {s.slug for s in now}
    if current.index < len(then) and then[current.index].slug not in headings:
        return then[current.index]
    return None


# ---------------------------------------------------------------- progress

def load() -> dict:
    """docs/rewrite.toml; written with the current commit as the baseline the first time."""
    if not STATE.exists():
        save({"baseline": (git("rev-parse", "HEAD") or "HEAD").strip(), "done": {}})
    state = tomllib.loads(STATE.read_text())
    state.setdefault("done", {})
    return state


def save(state: dict) -> None:
    lines = ["# The rewrite of the book, section by section. The book editor (site/edit.py)",
             "# keeps this file: commit it with the text, so the progress travels with it.",
             "# baseline: the version the rewrite started from, shown beside your text.",
             "# done: per chapter, the sections marked done (\"\" is the opening).",
             f'baseline = "{state["baseline"]}"', "", "[done]"]
    for name in sorted(state["done"]):
        if state["done"][name]:
            lines.append(f'"{name}" = [{", ".join(chr(34) + s + chr(34) for s in sorted(set(state["done"][name])))}]')
    STATE.write_text("\n".join(lines) + "\n")


def mark(file: str, section_slug: str, done: bool) -> None:
    state = load()
    marks = set(state["done"].get(file, []))
    (marks.add if done else marks.discard)(section_slug)
    state["done"][file] = sorted(marks)
    save(state)


def renamed(file: str, old: str, new: str) -> None:
    """A section's heading changed in the editor: its done mark follows it."""
    state = load()
    marks = state["done"].get(file, [])
    if old != new and old in marks:
        state["done"][file] = sorted((set(marks) - {old}) | {new})
        save(state)


def progress() -> dict:
    """Every chapter's sections, each with its words, whether it is done, and
    whether it differs from the baseline; and the baseline itself."""
    state = load()
    base = state["baseline"]
    commit = commit_of(base)
    out = []
    for path in chapters():
        text = path.read_text()
        now = sections(text)
        then = sections(version(base, path, commit) or "")
        done = set(state["done"].get(path.name, []))
        rows = []
        for s in now:
            old = match(s, now, then)
            rows.append({"index": s.index, "heading": s.heading, "slug": s.slug, "first": s.first, "last": s.last,
                         "words": s.words, "done": s.slug in done, "changed": old is None or not same(old.text, s.text)})
        words = sum(r["words"] for r in rows) or 1
        out.append({"file": path.name, "number": int(path.name[:2]),
                    "title": text.split("\n", 1)[0].removeprefix(f"# {int(path.name[:2])}. "),
                    "words": words, "done": sum(r["words"] for r in rows if r["done"]) / words,
                    "changed": sum(r["words"] for r in rows if r["changed"] and not r["done"]) / words,
                    "sections": rows})
    total = sum(c["words"] for c in out) or 1
    short = (git("log", "-1", "--format=%h %cs", base) or base).strip()
    return {"baseline": base, "baseline_label": short, "chapters": out,
            "done": sum(c["done"] * c["words"] for c in out) / total,
            "changed": sum(c["changed"] * c["words"] for c in out) / total}


# ---------------------------------------------------------------- comparing

TOKEN = re.compile(r"\s+|\w+|[^\w\s]")


def same(a: str, b: str) -> bool:
    """Equal but for line breaks and spacing, which Markdown doesn't show."""
    return " ".join(a.split()) == " ".join(b.split())


def changes(old: str, new: str) -> str:
    """`new` against `old`, word by word, as HTML: <del> what went, <ins> what
    came. Spacing and line breaks don't count as changes."""
    a, b = TOKEN.findall(old), TOKEN.findall(new)
    key = lambda tokens: [" " if t.isspace() else t for t in tokens]  # noqa: E731
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, key(a), key(b), autojunk=False).get_opcodes():
        if op == "equal":
            out.append(html.escape("".join(b[j1:j2])))
            continue
        if i2 > i1:
            out.append(f"<del>{html.escape(''.join(a[i1:i2]))}</del>")
        if j2 > j1:
            out.append(f"<ins>{html.escape(''.join(b[j1:j2]))}</ins>")
    return "".join(out)


# ---------------------------------------------------------------- flowing text

# The book's Markdown is wrapped at about 79 columns. The rewrite view shows
# each paragraph as one line, which the browser wraps to the pane, and wraps
# what changed back when it saves.
WIDTH = 79
STARTS_BLOCK = re.compile(r"^(#{1,6}(\s|$)|[-+*>](\s|$)|\d+[.)](\s|$)|\||<|`{3}|~{3}|=+$|-+$)")


def unwrap(markdown: str) -> str:
    """Each paragraph and list item on one line. Code, tables, headings, HTML
    and figure markers stay as they are."""
    out: list[str] = []
    fence = None
    for line in markdown.split("\n"):
        if line.lstrip()[:3] in ("```", "~~~"):
            mark = line.lstrip()[:3]
            fence = mark if fence is None else (None if mark == fence else fence)
            out.append(line)
        elif fence is None and out and open_ended(out[-1]) and continues(line, out[-1]):
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


def open_ended(line: str) -> bool:
    """Can the next line of a paragraph join this one?"""
    text = line.lstrip()
    return bool(text) and not line.startswith("    ") and not text.startswith(("#", "|", "<", "```", "~~~")) \
        and not line.endswith(("  ", "\\"))


LIST_ITEM = re.compile(r"^([-+*]|\d+[.)])(\s|$)")


def continues(line: str, above: str) -> bool:
    """Does this line go on with the paragraph or list item above it? A line
    such as "2022) was the year" does, in a paragraph: only "1." or "1)" can
    start a list there."""
    text = line.lstrip()
    if not text or line.startswith("    "):
        return False
    if re.match(r"\d+[.)](\s|$)", text) and not re.match(r"1[.)]", text) and not LIST_ITEM.match(above.lstrip()):
        return True
    return not STARTS_BLOCK.match(text)


def blocks(markdown: str) -> list[str]:
    """Markdown cut at blank lines, a code fence kept whole."""
    found, current, fence = [], [], None
    for line in markdown.split("\n"):
        mark = line.lstrip()[:3]
        if mark in ("```", "~~~"):
            fence = mark if fence is None else (None if mark == fence else fence)
        if not line.strip() and fence is None:
            if current:
                found.append("\n".join(current))
            current = []
        else:
            current.append(line)
    if current:
        found.append("\n".join(current))
    return found


def wrap(line: str) -> str:
    """One paragraph or list item, wrapped at WIDTH, never starting a line with
    something Markdown would read as a new block."""
    m = re.match(r"^(\s*)((?:[-+*]|\d+[.)])\s+)?", line)
    lead = m.group(0)
    hang = " " * len(lead) if m.group(2) else m.group(1)
    out, prefix, current = [], lead, []
    for word in line[len(lead):].split():
        if current and len(prefix + " ".join(current + [word])) > WIDTH and not STARTS_BLOCK.match(word):
            out.append(prefix + " ".join(current))
            prefix, current = hang, [word]
        else:
            current.append(word)
    out.append(prefix + " ".join(current))
    return "\n".join(out)


def rewrap(flowing: str, before: str) -> str:
    """What the rewrite view saves: `flowing` (paragraphs on one line) as the
    book's Markdown. A paragraph that didn't change keeps its lines from
    `before`, so a save changes only what you changed."""
    kept = {" ".join(b.split()): b for b in blocks(before)}
    out = []
    for block in blocks(flowing):
        if " ".join(block.split()) in kept:
            out.append(kept[" ".join(block.split())])
        elif block.lstrip()[:3] in ("```", "~~~") or any(l.startswith(("    ", "|", "<", "#")) for l in block.split("\n")):
            out.append(block)  # code, tables, HTML, headings: as typed
        else:
            out.append("\n".join(wrap(l) for l in block.split("\n")))
    return "\n\n".join(out)
