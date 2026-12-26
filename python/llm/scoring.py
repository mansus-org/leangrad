"""Chapters 27 and 29. The arithmetic of rewards and of probabilities, in plain numpy.

No model is needed here, so tests/test_scoring.py can check every function on
examples small enough to work out by hand.
"""

from __future__ import annotations

import re

import numpy as np

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# Chapter 27: a reward that a program can verify.

def to_number(text: str) -> float | None:
    """The last number in `text` ("$1,200." -> 1200.0), or None if there is none."""
    found = NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def stated_answer(response: str) -> float | None:
    """The number on the last "Answer:" line, or None if there is no such line."""
    _, marker, rest = response.rpartition("Answer:")
    return to_number(rest.strip().split("\n")[0]) if marker else None


def reward(response: str, truth: float) -> float:
    """1 if the response states the right answer in the requested form, else 0."""
    return float(stated_answer(response) == truth)


def advantages(rewards: np.ndarray) -> np.ndarray:
    """GRPO's advantages: rewards [prompts, samples], normalized within each prompt's
    group. A group whose rewards are all equal gets zeros: it teaches nothing."""
    centred = rewards - rewards.mean(axis=1, keepdims=True)
    spread = rewards.std(axis=1, keepdims=True)
    return np.divide(centred, spread, out=np.zeros_like(centred), where=spread > 0)


def pass_at_k(n: int, right: int, k: int) -> float:
    """The chance that k attempts, drawn without replacement from n of which `right`
    passed, include at least one that passed (Chen et al., 2021): 1 - C(n - right, k) / C(n, k)."""
    if n - right < k:
        return 1.0
    return float(1 - np.prod(1 - k / np.arange(n - right + 1, n + 1)))


# Chapter 29: what a list of option probabilities says.

def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def expected_level(p: np.ndarray) -> float:
    """The score of an ordered scale: the levels 0, 1, 2, ... averaged with weights p."""
    return float(p @ np.arange(len(p)))


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error (Guo et al., 2017). Group the answers by
    confidence; in each group compare the mean confidence with the share that was
    right; average the gaps, weighted by group size. 0 is perfect."""
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [abs(confidence[which == b].sum() - correct[which == b].sum()) for b in range(bins)]
    return float(sum(gaps) / len(confidence))


def nll(logits: list[np.ndarray], labels: list[int], temperature: float = 1.0) -> float:
    """Mean -log p(right option), with every row of logits divided by `temperature`."""
    return float(np.mean([-np.log(softmax(z / temperature)[y]) for z, y in zip(logits, labels)]))


def fit_temperature(logits: list[np.ndarray], labels: list[int]) -> float:
    """The one number that, dividing all logits, makes the right options likeliest.
    It changes how sure the model is, never which option comes first."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
    return float(min(grid, key=lambda t: nll(logits, labels, t)))
