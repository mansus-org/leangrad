"""Block quantization, on examples small enough to check by hand."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from quantize import bits_per_weight, dequantize, quantize  # noqa: E402


def test_a_block_by_hand():
    w = np.zeros((1, 32))
    w[0, :4] = [-0.8, 0.4, 0.06, 0.8]
    q, scale = quantize(w, 4)  # -0.8 becomes -8, so one step is 0.1
    assert np.isclose(scale[0, 0], 0.1)
    assert q[0, :4].tolist() == [-8, 4, 1, 7]  # +8 doesn't exist: 0.8 is clipped to 0.7


def test_error_is_at_most_half_a_step_except_when_clipped():
    w = np.random.default_rng(0).normal(size=(64, 64))
    for bits in (3, 4, 8):
        q, scale = quantize(w, bits)
        gap = np.abs(dequantize(q, scale, w.shape) - w).reshape(-1, 32)
        inside = q < 2 ** (bits - 1) - 1
        assert (gap <= np.abs(scale) / 2 + 1e-12)[inside].all()
        assert (gap <= np.abs(scale) + 1e-12).all()


def test_more_bits_less_error():
    w = np.random.default_rng(0).normal(size=(64, 64))
    errors = [np.abs(dequantize(*quantize(w, b), w.shape) - w).mean() for b in (2, 3, 4, 5, 6, 8)]
    assert errors == sorted(errors, reverse=True)


def test_zeros_survive_and_sizes_add_up():
    q, scale = quantize(np.zeros((2, 32)), 4)
    assert not dequantize(q, scale, (2, 32)).any()
    assert bits_per_weight(4) == 4.5  # 32 x 4 bits and one 16-bit scale: 18 bytes
