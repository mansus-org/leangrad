"""The cleaning rules, on small examples."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from clean import Index, MinHash, complaint, jaccard, normalize, shingles  # noqa: E402

WORDS = [f"w{i}" for i in range(5000)]


def test_normalize_hides_case_spacing_and_punctuation():
    assert normalize("What is  2 + 2?") == normalize("what is 2 2")


def test_rules():
    assert complaint("Yes.") == "too short"
    assert complaint("I'm sorry, but I can't help with that request today.") == "refusal"
    assert complaint("ha " * 200) == "repetitive"
    assert complaint("Water boils at 100 degrees Celsius at sea level.") is None


def test_cut_off_is_not_the_same_as_no_full_stop():
    prose = "The mill was closed for years. " * 3 + " ".join(WORDS[:50])
    assert complaint(prose + ". They walked back to the") == "cut off"
    assert complaint(prose + ". Then the old wheel began to turn and everyone who was watching felt") == "cut off"
    assert complaint(prose + ".\n\n1. Villa Borghese\n2. Piazza Navona") is None  # a list
    assert complaint(prose + ".\n\nWarmly,\n\nLucy") is None  # a letter


def test_minhash_agrees_as_often_as_the_sets_overlap():
    x = [int(i) for i in np.random.default_rng(1).choice(1 << 32, 400, replace=False)]
    a, b = set(x[:300]), set(x[100:])  # Jaccard 200 / 400
    h = MinHash(bands=500, rows=4)
    assert jaccard(a, b) == 0.5
    assert abs((h.signature(a) == h.signature(b)).mean() - 0.5) < 0.05


def test_index_finds_an_edited_copy_and_not_a_stranger():
    rng = np.random.default_rng(0)
    text = list(rng.choice(WORDS, 200))
    index = Index(0.7)
    s = shingles(" ".join(text))
    index.add(s, index.hash.keys(s))
    text[100] = "changed"
    copy, other = shingles(" ".join(text)), shingles(" ".join(rng.choice(WORDS, 200)))
    assert index.match(copy, index.hash.keys(copy)) is not None
    assert index.match(other, index.hash.keys(other)) is None
