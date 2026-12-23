"""The interpreter sessions in docs/answers.md print what the book says."""

import doctest
import re
from pathlib import Path

import pytest

TEXT = (Path(__file__).resolve().parents[2] / "docs" / "answers.md").read_text()
CHAPTERS = {int(n): body for n, body in re.findall(r"^## Chapter (\d+)\n(.*?)(?=^## |\Z)", TEXT, re.M | re.S)}


@pytest.mark.parametrize("n", CHAPTERS)
def test_answers(n):
    session = "\n".join(re.findall(r"^```pycon\n(.*?)^```$", CHAPTERS[n], re.M | re.S))
    # The blocks of a chapter are one session, so they share their names.
    test = doctest.DocTestParser().get_doctest(session, {}, f"chapter {n}", "docs/answers.md", 0)
    assert doctest.DocTestRunner().run(test).failed == 0


def test_every_warm_up_has_an_answer():
    for path in (Path(__file__).resolve().parents[2] / "docs").glob("[0-9]*.md"):
        asked = re.findall(r"^- \*\*([PI]\d)\.\*\*", path.read_text(), re.M)
        answered = re.findall(r"^\*\*([PI]\d)\.\*\*", CHAPTERS.get(int(path.name[:2]), ""), re.M)
        assert asked == answered, path.name
