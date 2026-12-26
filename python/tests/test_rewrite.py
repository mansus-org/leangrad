"""The rewrite view of the book editor (site/rewrite.py): chapters cut into
sections, each matched with the same section of an older version, and the
progress kept in docs/rewrite.toml.

    uv run --group site --group test pytest tests/test_rewrite.py
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import rewrite  # noqa: E402

CHAPTER = """# 9. A chapter

The opening, two lines
of it.

## First steps

Text.

```sh
## not a heading: a comment in code
```

## Second

More.


"""


def test_a_chapter_is_cut_at_its_headings():
    s = rewrite.sections(CHAPTER)
    assert [x.heading for x in s] == ["Opening", "First steps", "Second"]
    assert [x.slug for x in s] == ["", "first-steps", "second"]
    assert [(x.first, x.last) for x in s] == [(3, 4), (6, 12), (14, 16)]  # blank lines between them stay outside
    assert s[1].text.endswith("## not a heading: a comment in code\n```")
    assert s[0].words == 6


def test_every_line_of_every_chapter_is_in_a_section():
    for path in rewrite.chapters():
        lines = path.read_text().split("\n")
        covered = {n for s in rewrite.sections("\n".join(lines)) for n in range(s.first, s.last + 1)}
        lost = [i + 1 for i, line in enumerate(lines) if i and line.strip() and i + 1 not in covered]
        assert not lost, f"{path.name}: lines {lost[:5]} are in no section"


def test_a_section_meets_its_older_self():
    then = rewrite.sections(CHAPTER)
    now = rewrite.sections(CHAPTER.replace("## Second", "## The second, renamed").replace("## First steps", "## First steps\n\nNew."))
    assert rewrite.match(now[1], now, then).heading == "First steps"  # same heading
    assert rewrite.match(now[2], now, then).heading == "Second"  # renamed: same place, and its old heading is gone
    added = rewrite.sections(CHAPTER + "## Third\n\nNew.\n")
    assert rewrite.match(added[3], added, then) is None  # new


def test_changes_are_marked_word_by_word():
    assert rewrite.changes("The quick fox.", "The slow fox!") == "The <del>quick</del><ins>slow</ins> fox<del>.</del><ins>!</ins>"
    assert rewrite.changes("a < b", "a < b") == "a &lt; b"
    assert rewrite.changes("one\ntwo  three", "one two three") == "one two three"  # spacing isn't a change


def test_the_editor_flows_paragraphs_and_saves_them_wrapped():
    before = "One line\nof a paragraph.\n\n- an item\n  that goes on\n- another\n\n    indented code\n    stays\n\n```sh\ncode\nstays\n```"
    flow = rewrite.unwrap(before)
    assert flow == "One line of a paragraph.\n\n- an item that goes on\n- another\n\n    indented code\n    stays\n\n```sh\ncode\nstays\n```"
    assert rewrite.rewrap(flow, before) == before  # nothing changed: every line as it was
    edited = flow.replace("One line of a paragraph.", "A longer first paragraph, " + "with many more words " * 5 + "and an item - 3 that must not start a line.")
    out = rewrite.rewrap(edited, before)
    assert out.endswith(before[before.index("\n\n"):])  # the untouched blocks keep their lines
    first = out.split("\n\n")[0].split("\n")
    assert len(first) > 1 and all(len(l) <= rewrite.WIDTH for l in first)
    assert not any(l.startswith(("- ", "3 ")) for l in first[1:])  # no line turned into a list item


def test_flowing_and_wrapping_never_change_the_book():
    pytest.importorskip("markdown_it")  # the site group
    import build
    norm = lambda h: " ".join(re.sub(r">\s+<", "><", h).split())  # noqa: E731
    for path in rewrite.chapters():
        for s in rewrite.sections(path.read_text()):
            flow = rewrite.unwrap(s.text)
            assert rewrite.rewrap(flow, s.text) == s.text, (path.name, s.heading)
            shown = norm(build.md.render(s.text))
            assert norm(build.md.render(flow)) == shown, (path.name, s.heading)
            assert norm(build.md.render(rewrite.rewrap(flow, ""))) == shown, (path.name, s.heading)


def test_done_marks_follow_a_renamed_section(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "STATE", tmp_path / "rewrite.toml")
    rewrite.mark("09-a-chapter.md", "first-steps", True)
    rewrite.mark("09-a-chapter.md", "", True)
    assert rewrite.load()["done"]["09-a-chapter.md"] == ["", "first-steps"]
    rewrite.renamed("09-a-chapter.md", "first-steps", "the-first-steps")
    assert rewrite.load()["done"]["09-a-chapter.md"] == ["", "the-first-steps"]
    rewrite.mark("09-a-chapter.md", "", False)
    assert rewrite.load()["done"]["09-a-chapter.md"] == ["the-first-steps"]


def test_progress_against_the_last_commit(tmp_path, monkeypatch):
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(rewrite, "STATE", tmp_path / "rewrite.toml")
    rewrite.save({"baseline": head, "done": {"01-models-data-loss.md": [""]}})
    p = rewrite.progress()
    assert len(p["chapters"]) == len(rewrite.chapters()) and p["baseline"] == head
    first = p["chapters"][0]
    assert first["sections"][0]["done"] and 0 < first["done"] < 1
    for c in p["chapters"]:
        unchanged = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", f"docs/{c['file']}"]).returncode == 0
        if unchanged:  # a chapter as committed has nothing edited
            assert not any(s["changed"] for s in c["sections"]), c["file"]
