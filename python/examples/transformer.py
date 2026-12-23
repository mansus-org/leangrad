"""Chapter 20 (docs/20-building-a-transformer.md): a transformer trained on our own engine.

A character-level language model (leangrad/transformer.py) learns to write
like this repository: its corpus is the repository's own docs and source.
Every op runs through our tape, our reverse mode and our Vulkan kernels.

    1. check    on a tiny configuration: the tape's gradients against central
                differences (CPU, float64); on the real one: GPU against CPU
    2. train    forward and backward on the GPU, Adam on the host
    3. sample   generate text, one character at a time, the slow way (the
                whole window per character; chapter 22 makes it fast), and save
                the model to examples/work/tiny.npz

Inside nix-shell, from python/ (after `lake build tape_vk`):
    uv run examples/transformer.py [--steps 600] [--device 0]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from leangrad import Tape, cpu, grad
from leangrad import transformer as tf
from leangrad.gpu import vulkan
from leangrad.gpu.backend import Compiled
from leangrad.gradcheck import max_rel_err, numeric_grad

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "python" / "examples" / "work" / "tiny.npz"  # the trained model


def corpus() -> str:
    """This repository's own text: the book, the Lean engine, the kernels."""
    files = (sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "LeanGrad").rglob("*.lean"))
             + sorted((ROOT / "gpu" / "kernels").glob("*.comp")))
    return "\n\n".join(f.read_text() for f in files)


def check_gradients() -> float:
    """Gradient check of the whole model, on a configuration small enough for
    central differences: every parameter entry, two forward passes each."""
    cfg = tf.Config(vocab=7, dim=8, heads=2, layers=1, hidden=8)
    t = Tape()
    _, loss, params = tf.build(t, cfg, length=6)
    grads = grad(t, loss, list(params.values()))
    rng = np.random.default_rng(1)
    env = {**tf.init(cfg, rng), "ids": rng.integers(0, 7, 6), "targets": rng.integers(0, 7, 6)}
    vals = cpu.run(t, env)
    return max(max_rel_err(vals[g], numeric_grad(t, loss, env, name))
               for name, g in zip(params, grads))


class Adam:
    """Adam (Kingma & Ba, 2015): per-entry step sizes from running averages of
    the gradient (m, the direction) and of its square (v, the scale). Each
    parameter moves by about lr, whatever its gradient's size."""

    def __init__(self, params: dict[str, np.ndarray], betas=(0.9, 0.99), eps=1e-8) -> None:
        self.m = {k: np.zeros_like(p) for k, p in params.items()}
        self.v = {k: np.zeros_like(p) for k, p in params.items()}
        self.b1, self.b2, self.eps, self.t = *betas, eps, 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float) -> None:
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            m_hat = self.m[k] / (1 - self.b1 ** self.t)  # corrects the bias toward 0 of early averages
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--device", type=int, default=0)
    args.add_argument("--steps", type=int, default=600)
    args.add_argument("--length", type=int, default=128, help="tokens per sequence")
    args.add_argument("--batch", type=int, default=8, help="sequences per step")
    args.add_argument("--lr", type=float, default=3e-3)
    opts = args.parse_args()

    # 1. Check.
    print(f"gradient check (tiny model, CPU): max rel err {check_gradients():.2e}")
    text = corpus()
    chars = tf.Chars(text)
    data = chars.encode(text)
    split = int(len(data) * 0.9)
    train, val = data[:split], data[split:]
    cfg = tf.Config(vocab=len(chars.alphabet))
    T = opts.length
    rng = np.random.default_rng(0)
    params = tf.init(cfg, rng)
    print(f"corpus: {len(text):,} characters, {cfg.vocab} distinct; "
          f"model: {sum(p.size for p in params.values()):,} parameters")

    t = Tape()
    logits, loss, nodes = tf.build(t, cfg, T)
    names = list(nodes)
    grads = grad(t, loss, [nodes[k] for k in names])
    gpu = vulkan.Backend(opts.device)
    step_tape = Compiled(gpu, t, [loss, *grads])
    dispatches, barriers = step_tape.program.stats()
    print(f"tape: {len(t.nodes)} nodes -> {dispatches} dispatches, {barriers} barriers "
          f"on {gpu.device}")

    def window(source: np.ndarray) -> dict[str, np.ndarray]:
        """A random stretch of T + 1 tokens: inputs, and the same shifted by one."""
        s = rng.integers(0, len(source) - T - 1)
        return {"ids": source[s:s + T], "targets": source[s + 1:s + T + 1]}

    batch = window(train)
    step_tape.write({**params, **batch})
    out = step_tape.run()
    ref = cpu.run(t, {**params, **batch})
    err = max(max_rel_err(o, ref[v]) for o, v in zip(out, [loss, *grads]))
    print(f"GPU f32 vs CPU f64 on the full model: loss {float(out[0]):.4f}, max rel err {err:.2e}")

    # 2. Train.
    adam = Adam(params)
    forward = Tape()
    fwd_logits, fwd_loss, _ = tf.build(forward, cfg, T)
    evaluate = Compiled(gpu, forward, [fwd_loss, fwd_logits])

    def val_loss(n: int = 20) -> float:
        evaluate.write(params)
        total = 0.0
        for _ in range(n):
            evaluate.write(window(val))
            total += float(evaluate.run()[0])
        return total / n

    print(f"step 0: val loss {val_loss():.3f} (uniform guessing: {math.log(cfg.vocab):.3f})")
    start = time.perf_counter()
    for step in range(1, opts.steps + 1):
        step_tape.write(params)
        total = {k: np.zeros_like(p) for k, p in params.items()}
        train_loss = 0.0
        for _ in range(opts.batch):  # gradient accumulation: B sequences, one run each
            step_tape.write(window(train))
            out = step_tape.run()
            train_loss += float(out[0]) / opts.batch
            for k, g in zip(names, out[1:]):
                total[k] += g / opts.batch
        norm = math.sqrt(sum(float((g * g).sum()) for g in total.values()))
        if norm > 1.0:  # clip the gradient's global norm to 1
            total = {k: g / norm for k, g in total.items()}
        warm = min(1.0, step / 30)  # linear warmup, then cosine decay to 10%
        lr = opts.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / opts.steps)))
        adam.step(params, total, lr)
        if step % 100 == 0 or step == opts.steps:
            elapsed = time.perf_counter() - start
            print(f"step {step}: train loss {train_loss:.3f}, val loss {val_loss():.3f}, "
                  f"{step * opts.batch * T / elapsed:,.0f} tokens/s", flush=True)

    # 3. Sample: run the forward tape on the text so far; the logits of the last
    # real position give the next character's probabilities.
    evaluate.write(params)
    context = list(chars.encode("-- "))
    temperature = 0.8  # < 1 sharpens the distribution: fewer odd characters
    for _ in range(400):
        window_ids = context[-T:]
        ids = np.zeros(T)
        ids[:len(window_ids)] = window_ids  # positions after the text don't affect it (causal)
        evaluate.write({"ids": ids, "targets": np.zeros(T)})
        row = evaluate.run()[1][len(window_ids) - 1] / temperature
        p = np.exp(row - row.max())
        context.append(int(rng.choice(cfg.vocab, p=p / p.sum())))
    print("\nsample:\n" + chars.decode(context))

    # Keep the model for examples/generate.py and examples/grpo.py.
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MODEL, alphabet=np.array(chars.alphabet), dim=cfg.dim, heads=cfg.heads,
             layers=cfg.layers, hidden=cfg.hidden, **params)
    print(f"saved {MODEL.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
