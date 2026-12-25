"""The reward and calibration arithmetic of llm/scoring.py, on cases worked out by hand."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from scoring import advantages, ece, expected_level, fit_temperature, pass_at_k, reward, softmax, stated_answer, to_number  # noqa: E402


def test_numbers():
    assert to_number("that makes $1,200.") == 1200
    assert to_number("from 3 to -4.5 degrees") == -4.5
    assert to_number("none") is None


def test_reward_needs_the_stated_answer():
    assert reward("2 + 2 = 4\nAnswer: 4", 4) == 1
    assert reward("Answer: $4.00", 4) == 1
    assert reward("Answer: 5", 4) == 0
    assert reward("so it is 4", 4) == 0  # right, but not in the requested form
    assert stated_answer("Answer: 3\nno wait\nAnswer: 4\n9 left") == 4  # the last one, that line only
    assert reward("Answer:", 4) == 0


def test_advantages():
    a = advantages(np.array([[1.0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]]))
    assert np.allclose(a[0], [np.sqrt(3), *[-1 / np.sqrt(3)] * 3])
    assert (a[1:] == 0).all()


def test_pass_at_k():
    assert pass_at_k(2, 1, 1) == 0.5
    assert pass_at_k(4, 1, 2) == 0.5  # 1 - C(3, 2) / C(4, 2)
    assert pass_at_k(16, 0, 16) == 0 and pass_at_k(16, 1, 16) == 1
    assert abs(pass_at_k(16, 4, 1) - 0.25) < 1e-12


def test_expected_level():
    assert expected_level(np.array([0, 0.5, 0.5])) == 1.5


def test_ece():
    sure = np.full(10, 0.8)
    assert np.isclose(ece(sure, np.array([1] * 8 + [0] * 2)), 0)  # right 80% of the time: calibrated
    assert np.isclose(ece(sure, np.array([1] * 5 + [0] * 5)), 0.3)
    assert np.isclose(ece(np.ones(4), np.ones(4)), 0)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 1.5, (4000, 4))
    labels = [int(rng.choice(4, p=softmax(z))) for z in honest]
    assert abs(fit_temperature(list(3 * honest), labels) - 3) < 0.3  # 3 times too sure
