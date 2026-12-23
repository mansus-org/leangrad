"""Chapter 30: the same model in fewer bits, scored.

Cut every weight matrix into blocks of 32 numbers. Each block keeps one scale,
and each number becomes a small integer:

    w  ~  scale * q,     q an integer of `bits` bits

The model is then scored on chapter 29's test decisions, with the weights
rounded this way. The rounded numbers are written back as floats, so this
measures the damage and the size, not the speed (that needs integer kernels,
such as llama.cpp's).

    uv run --group llm llm/quantize.py [--model system_one] [--bits 8 6 5 4 3 2]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

BLOCK = 32


def quantize(w: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Integers [n, 32] and scales [n, 1] for a matrix whose size is a multiple of 32.
    The entry farthest from zero gets the most negative integer, -2^(bits-1): the
    integers reach one step further on that side."""
    blocks = w.reshape(-1, BLOCK)
    far = np.take_along_axis(blocks, np.abs(blocks).argmax(axis=1, keepdims=True), axis=1)
    low = -(2 ** (bits - 1))
    scale = far / low
    q = np.divide(blocks, scale, out=np.zeros_like(blocks), where=scale != 0)
    return np.clip(np.rint(q), low, -low - 1).astype(np.int8), scale


def dequantize(q: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return (q * scale).reshape(shape)


def bits_per_weight(bits: int) -> float:
    """Every block also stores its scale, as a 16-bit float."""
    return bits + 16 / BLOCK


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import system_one as s1
    from common import WORK

    args = argparse.ArgumentParser()
    args.add_argument("--model", default="system_one", help="a directory of llm/work")
    args.add_argument("--bits", type=int, nargs="+", default=[8, 6, 5, 4, 3, 2])
    args.add_argument("--seed", type=int, default=0, help="the seed the model was trained with: it picks the test")
    opts = args.parse_args()

    tok = AutoTokenizer.from_pretrained(WORK / opts.model)
    model = AutoModelForCausalLM.from_pretrained(WORK / opts.model, dtype=torch.float32).to("cuda")
    letters = s1.letter_ids(tok)
    _, _, test, _ = s1.decisions(tok, 4000, 1000, 512, opts.seed)
    matrices = {k: p for k, p in model.named_parameters() if p.ndim == 2}
    others = sum(p.numel() for p in model.parameters() if p.ndim != 2)
    original = {k: p.detach().cpu().numpy() for k, p in matrices.items()}
    count = sum(w.size for w in original.values())
    print(f"{count:,} weights in {len(original)} matrices, {others:,} others stay in 16 bits")

    s1.report(f"16 bits, {(count + others) * 2 / 1e6:,.0f} MB", test, s1.predict(model, letters, test))
    for bits in opts.bits:
        error = 0.0
        with torch.no_grad():
            for k, w in original.items():
                q, scale = quantize(w, bits)
                rounded = dequantize(q, scale.astype(np.float16), w.shape).astype(np.float32)
                error += float(((rounded - w) ** 2).sum()) / float((w ** 2).sum()) / len(original)
                matrices[k].copy_(torch.from_numpy(rounded))
        size = (count * bits_per_weight(bits) / 8 + others * 2) / 1e6
        s1.report(f"{bits} bits, {size:,.0f} MB, relative error of the weights {error ** 0.5:.1%}",
                  test, s1.predict(model, letters, test))
    return 0


if __name__ == "__main__":
    sys.exit(main())
