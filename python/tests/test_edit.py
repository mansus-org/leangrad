"""The book editor (site/edit.py): every text the page shows names the file and
lines it comes from, so it can be edited on the page, and an edit replaces
exactly those lines.

    uv run --group site --group test pytest tests/test_edit.py
"""

import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
pytest.importorskip("markdown_it")  # the site group
import build  # noqa: E402
import edit  # noqa: E402


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("edit")
    build.build(out, edit=True, books=False)
    yield (out / "index.html").read_text()
    build.EDIT = False


def ranges(page: str) -> dict[str, list[tuple[int, int]]]:
    found: dict[str, list[tuple[int, int]]] = {}
    for file, first, last in re.findall(r'data-src="([^"]+)" data-lines="(\d+)-(\d+)"', page):
        found.setdefault(file, []).append((int(first), int(last)))
    return found


def missed(page: str, file: str, skip: int = 0) -> list[int]:
    """The non-blank lines of a file, after the first `skip`, that no text on the page names."""
    covered = {n for a, b in ranges(page).get(file, []) for n in range(a, b + 1)}
    lines = (ROOT / file).read_text().split("\n")
    return [i + 1 for i, line in enumerate(lines) if i >= skip and line.strip() and i + 1 not in covered]


def test_every_line_of_every_chapter_can_be_edited(page):
    for path in sorted((ROOT / "docs").glob("[0-9][0-9]-*.md")):
        lost = missed(page, f"docs/{path.name}")
        assert not lost, f"docs/{path.name}: lines {lost[:10]} are not editable on the page"


@pytest.mark.parametrize("name", ["answers.md", "verification.md"])
def test_answers_and_checking_can_be_edited(page, name):
    assert not missed(page, f"docs/{name}", skip=1)  # line 1 is the title, which the page takes from text.toml


def test_glossary_entries_can_be_edited(page):
    text = (ROOT / "docs" / "glossary.md").read_text()
    entries = [i + 1 for i, line in enumerate(text.split("\n")) if line.startswith("- **")]
    covered = {n for a, b in ranges(page)["docs/glossary.md"] for n in range(a, b + 1)}
    assert entries and set(entries) <= covered


def test_every_range_is_real(page):
    for file, spans in ranges(page).items():
        count = len((ROOT / file).read_text().split("\n"))
        assert all(1 <= a <= b <= count for a, b in spans), file


def test_every_string_comes_from_text_toml(page):
    text = tomllib.loads((ROOT / "site" / "text.toml").read_text())
    keys = set(re.findall(r'data-key="([\w.]+)"', page))
    assert {"book.title", "book.subtitle", "contents.start", "nav.book", "footer.text"} <= keys
    for key in keys:
        section, name = key.split(".")
        assert name in text[section], key


def test_the_published_site_names_no_sources():
    build.EDIT = False
    assert build.src("docs/01-models-data-loss.md", 1) == "" and build.key_src("nav.book") == ""


def test_an_edit_replaces_its_lines():
    text = "# Title\n\nOne.\n\nTwo,\nthree.\n\nFour.\n"
    assert edit.replace_lines(text, 5, 6, "Two,\nthree.", "Two and three.") == "# Title\n\nOne.\n\nTwo and three.\n\nFour.\n"
    assert edit.replace_lines(text, 3, 3, "One.", "One.\n\nOne and a half.\n") == \
        "# Title\n\nOne.\n\nOne and a half.\n\nTwo,\nthree.\n\nFour.\n"
    assert edit.replace_lines(text, 3, 3, "One.", "") == "# Title\n\nTwo,\nthree.\n\nFour.\n"  # no double blank
    with pytest.raises(ValueError, match="changed"):
        edit.replace_lines(text, 3, 3, "Uno.", "One!")  # someone changed the file meanwhile


def test_a_string_edit_keeps_the_rest_of_text_toml():
    text = '# A comment\n[book]\ntitle = "The Book"\n\n[nav]\n# Nav\ntitle = "Home"\nback = "Back"\n'
    out = edit.set_key(text, "nav.title", "Home", 'The "home" page')
    assert out == '# A comment\n[book]\ntitle = "The Book"\n\n[nav]\n# Nav\ntitle = "The \\"home\\" page"\nback = "Back"\n'
    assert tomllib.loads(out)["nav"]["title"] == 'The "home" page'
    with pytest.raises(ValueError, match="changed"):
        edit.set_key(text, "book.title", "Another Book", "X")


def test_the_editor_changes_only_texts():
    assert edit.editable("docs/README.md").name == "README.md"
    assert edit.editable("site/text.toml").name == "text.toml"
    for wrong in ("site/build.py", "../outside.md", ".git/HEAD", "docs/no-such-chapter.md"):
        with pytest.raises(ValueError):
            edit.editable(wrong)
