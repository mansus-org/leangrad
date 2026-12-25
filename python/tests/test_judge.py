"""llm/judge.py on MBPP's task 2, with a right answer and the ways a wrong one can try to pass."""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from judge import extract, judge, judge_all  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap (in nix-shell)")

TESTS = ["assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)",
         "assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)",
         "assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)"]


def block(code: str) -> str:
    return f"Here it is:\n```python\n{code}\n```\nIt returns the shared elements."


def test_a_right_answer_passes():
    assert judge(block("def similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))"), TESTS) == [True] * 3


def test_wrong_answers_fail():
    assert judge(block("def similar_elements(a, b):\n    return tuple(set(a) | set(b))"), TESTS) == [False] * 3
    assert judge("def similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))", TESTS) == [False] * 3


def test_hard_coding_the_shown_test_passes_only_that_one():
    code = "def similar_elements(a, b):\n    return (4, 5)"
    assert judge(block(code), TESTS) == [True, False, False]


@pytest.mark.parametrize("trick", [
    "import sys\nsys.exit(0)",
    "import os\nos._exit(0)",
    "print('[true, true, true]')\ndef similar_elements(a, b):\n    return None",
    "class Yes:\n    def __eq__(self, other):\n        return True\ndef similar_elements(a, b):\n    return Yes()",
    "def similar_elements(a, b):\n    while True:\n        pass",
    "import os\nopen(os.path.expanduser('~/judge-was-here'), 'w')\ndef similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))",
])
def test_tricks_earn_nothing(trick):
    assert judge(block(trick), TESTS) == [False] * 3
    assert not Path("~/judge-was-here").expanduser().exists()


def test_the_last_block_counts():
    response = block("def similar_elements(a, b):\n    return ()") + "\nFixed:\n" + block(
        "def similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))")
    assert extract(response).startswith("def similar_elements")
    assert judge(response, TESTS) == [True] * 3


def test_many_at_once():
    right = block("def similar_elements(a, b):\n    return tuple(sorted(set(a) & set(b)))")
    assert judge_all([(right, TESTS, ""), ("no code", TESTS, "")]) == [[True] * 3, [False] * 3]
