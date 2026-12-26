"""Draw every figure of the book's website as SVG.

    cd python && uv run ../site/figures/make.py [name ...]

With names, only those figures are drawn. Every figure is a Python function
that returns SVG: here, in diagrams.py, or in a part*.py module (one per part
of the book, every part*.py found is drawn). A marker in a chapter places it:
<!-- figure: name | caption -->. The book editor (mansus-org/books) edits, moves
and starts figures from the page.

Data figures are drawn here from measurements and real model outputs: every
measured number below names the program that measured it, and the rest are
computed (a real plan, a real trained model, the real schedule formula).
Conceptual diagrams are drawn in diagrams.py. Everything is drawn in two inks
through CSS classes that the site's style.css defines, so every figure follows
the light and dark themes; tones are dither patterns defined inside the figure.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(HERE))

from diagrams import DIAGRAMS, tone_level, tone_pattern  # noqa: E402

# Measured on the Radeon 8060S (the book says how to rerun each).
PERCEPTRON_MS = {"fused": 2.61, "unfused": 5.60}  # python/bench/perceptron.py, one step
PERCEPTRON_FLOP = 4 * 131072 * 1024  # forward X·w and backward Xᵀg: 2 FLOP each per entry of X
X_BYTES = 131072 * 1024 * 4  # X in float32: 512 MiB
GEMM = {  # python/bench/gemm.py, GFLOP/s for n x n times n x n, median of three runs
    "n": [256, 512, 1024, 2048, 4096],
    "naive": [375, 879, 729, 445, None],
    "tiled": [544, 2567, 4536, 3920, 3784],
    "torch float32": [630, 1156, 1430, 3044, 3132],
    "torch bfloat16": [725, 2076, 14747, 22609, 23657],
}
BANDWIDTH = 256  # GB/s: 256-bit LPDDR5X-8000, the figure on paper


def svg(width: int, height: int, title: str, body: str, defs: str = "") -> str:
    defs = f"<defs>{defs}</defs>\n" if defs else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{title}">\n'
            f"<title>{title}</title>\n{defs}{body}</svg>\n")


def text(x, y, s, cls="", anchor="start", rotate=None):
    c = f' class="{cls}"' if cls else ""
    t = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return f'<text x="{x:.1f}" y="{y:.1f}"{c} text-anchor="{anchor}"{t}>{s}</text>\n'


def line(x1, y1, x2, y2, cls, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"{extra}/>\n'


def dot(x, y, cls, r=4.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>\n'


def descent():
    """Gradient descent on L(w) = (w - 3)^2 + 1 from w = 0, lr = 0.3: real steps."""
    width, height = 680, 300
    left, right, top, bottom = 30, 30, 20, 40
    pw, ph = width - left - right, height - top - bottom
    L = lambda w: (w - 3) ** 2 + 1  # noqa: E731
    x = lambda w: left + pw * (w + 0.5) / 7  # noqa: E731  (w from -0.5 to 6.5)
    y = lambda v: top + ph * (1 - v / 14)  # noqa: E731  (L from 0 to 14)
    curve = " ".join(f"{x(w):.1f},{y(L(w)):.1f}" for w in np.linspace(-0.5, 6.5, 141) if L(w) <= 14)
    out = [line(left, top + ph, left + pw, top + ph, "thin"), f'<polyline points="{curve}" class="ink"/>\n']
    w, steps = 0.0, [0.0]
    for _ in range(4):
        w -= 0.3 * 2 * (w - 3)  # dL/dw = 2 (w - 3)
        steps.append(w)
    for a, b in zip(steps, steps[1:]):
        out.append(line(x(a), y(L(a)), x(b), y(L(b)), "grad", ' marker-end="url(#descent-step)"'))
    for i, s in enumerate(steps):
        out.append(dot(x(s), y(L(s)), "solid"))
        if i < 3:
            out.append(text(x(s) - 10, y(L(s)) + 4, f"w{'₀₁₂'[i]}", "small", "end"))
    out.append(text(x(1.55), 34, "L(w) = (w − 3)² + 1,  lr = 0.3", "small"))
    for i, s in enumerate(steps):
        out.append(text(x(1.55), 58 + i * 20, f"step {i}:  w = {s:.2f}   L = {L(s):5.2f}", "mono pre"))
    out.append(text(x(3), top + ph + 24, "the minimum: w = 3, L = 1", "small", "middle"))
    defs = ('<defs><marker id="descent-step" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="solid-grad"/>'
            '</marker></defs>\n')
    return svg(width, height, "Four steps of gradient descent with learning rate 0.3", defs + "".join(out))


def roofline():
    """Log-log: arithmetic intensity (FLOP per byte) against GFLOP/s."""
    width, height = 680, 380
    left, right, top, bottom = 70, 20, 20, 56
    pw, ph = width - left - right, height - top - bottom
    lx = lambda v: left + pw * (math.log10(v) + 1) / 4  # noqa: E731  (0.1 to 1,000 FLOP/byte)
    ly = lambda v: top + ph * (1 - (math.log10(v) - 1) / 4)  # noqa: E731  (10 to 100,000 GFLOP/s)
    out = []
    for e in range(-1, 4):
        out.append(line(lx(10 ** e), top, lx(10 ** e), top + ph, "rule"))
        out.append(text(lx(10 ** e), top + ph + 20, f"{10 ** e:g}", "small", "middle"))
    for e in range(1, 6):
        out.append(line(left, ly(10 ** e), left + pw, ly(10 ** e), "rule"))
        out.append(text(left - 8, ly(10 ** e) + 5, f"{10 ** e:,}", "small", "end"))
    out.append(text(left + pw / 2, height - 8, "arithmetic intensity: FLOP per byte moved", "small", "middle"))
    out.append(text(16, top + ph / 2, "GFLOP/s", "small", "middle", rotate=-90))
    # The memory roof: a kernel moving B bytes at 256 GB/s can do at most intensity x 256 GFLOP/s.
    x0, x1 = 0.1, 100_000 / BANDWIDTH
    out.append(line(lx(x0), ly(x0 * BANDWIDTH), lx(x1), ly(x1 * BANDWIDTH), "ink"))
    angle = math.degrees(math.atan2(ly(x1 * BANDWIDTH) - ly(x0 * BANDWIDTH), lx(x1) - lx(x0)))
    out.append(text(lx(1.4), ly(1.4 * BANDWIDTH) - 8, f"memory roof: {BANDWIDTH} GB/s", "small", "start", angle))
    best = max(v for v in GEMM["tiled"] if v)
    out.append(line(left, ly(best), left + pw, ly(best), "thin", ' stroke-dasharray="5 4"'))
    out.append(text(left + 8, ly(best) - 8, f"our fastest kernel: {best / 1000:.1f} TFLOP/s", "small"))
    # Measured kernels.
    fused = PERCEPTRON_FLOP / PERCEPTRON_MS["fused"] / 1e6  # GFLOP/s; X read once
    unfused = PERCEPTRON_FLOP / PERCEPTRON_MS["unfused"] / 1e6  # X read twice
    gemm_ai = 1024 / 6  # 2n³ FLOP on 3n² floats of 4 bytes, n = 1024
    k = GEMM["n"].index(1024)
    points = [(PERCEPTRON_FLOP / X_BYTES, fused, "solid", "perceptron step, fused", 10, 18),
              (PERCEPTRON_FLOP / (2 * X_BYTES), unfused, "hollow", "perceptron step, unfused", 10, 20),
              (gemm_ai, GEMM["tiled"][k], "solid", "tiled GEMM, n = 1024", -10, 22),
              (gemm_ai, GEMM["naive"][k], "hollow", "naive GEMM, n = 1024", -10, 5),
              (2 * gemm_ai, GEMM["torch bfloat16"][k], "hollow", "PyTorch bf16, n = 1024", 0, -12)]
    for ai, perf, cls, label, dx, dy in points:
        out.append(dot(lx(ai), ly(perf), cls, 5))
        anchor = "start" if dx > 0 else "end" if dx < 0 else "middle"
        out.append(text(lx(ai) + dx, ly(perf) + dy, label, "small", anchor))
    return svg(width, height, "Roofline of this machine with four measured kernels", "".join(out))


def gemm():
    width, height = 680, 340
    left, right, top, bottom = 70, 150, 20, 50
    pw, ph = width - left - right, height - top - bottom
    series = [k for k in ("naive", "torch float32", "torch bfloat16", "tiled") if k in GEMM]
    lo, hi = math.log10(300), math.log10(30_000)  # a log axis: float32 and bfloat16 both stay readable
    x = lambda n: left + pw * (math.log2(n) - 8) / 4  # noqa: E731  (n from 256 to 4096)
    y = lambda v: top + ph * (1 - (math.log10(v) - lo) / (hi - lo))  # noqa: E731
    out = []
    for g in (300, 1000, 3000, 10_000, 30_000):
        out.append(line(left, y(g), left + pw, y(g), "rule"))
        out.append(text(left - 8, y(g) + 5, f"{g:,}", "small", "end"))
    for n in GEMM["n"]:
        out.append(text(x(n), top + ph + 22, str(n), "small", "middle"))
    out.append(text(left + pw / 2, height - 6, "n: multiplying two n × n matrices", "small", "middle"))
    out.append(text(16, top + ph / 2, "GFLOP/s (log scale)", "small", "middle", rotate=-90))
    labels = {"tiled": "LeanGrad tiled", "naive": "LeanGrad naive",
              "torch float32": "PyTorch float32", "torch bfloat16": "PyTorch bfloat16"}
    ends = []
    for key in series:
        pts = [(x(n), y(v)) for n, v in zip(GEMM["n"], GEMM[key]) if v is not None]
        style = {"naive": ' stroke-dasharray="5 4"',
                 "torch bfloat16": ' stroke-dasharray="1 3" stroke-linecap="round"'}.get(key, "")
        cls = "heavy" if key == "tiled" else "thin"
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" class="{cls}"{style}/>\n')
        for a, b in pts:
            out.append(dot(a, b, "solid" if key == "tiled" else "hollow", 3.5))
        ends.append([pts[-1][0] + 10, pts[-1][1] + 5, key])
    ends.sort(key=lambda e: e[1])  # keep end labels at least 18 px apart
    for a, b in zip(ends, ends[1:]):
        b[1] = max(b[1], a[1] + 18)
    for ex, ey, key in ends:
        out.append(text(ex, ey, labels[key], "link" if key == "tiled" else "small"))
    return svg(width, height, "Matrix multiplication speed in GFLOP/s, by matrix size", "".join(out))


def schedule():
    """The learning rate over a distillation run: the formula of lr_at in python/llm/distill.py."""
    width, height = 680, 260
    left, right, top, bottom = 80, 30, 20, 46
    pw, ph = width - left - right, height - top - bottom
    total, peak = 1000, 3e-5
    warmup = max(1, int(0.05 * total))

    def lr_at(step: int) -> float:  # copied from distill.py
        if step < warmup:
            return peak * (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    x = lambda s: left + pw * s / total  # noqa: E731
    y = lambda v: top + ph * (1 - v / peak)  # noqa: E731
    out = []
    for i, label in enumerate(["0", "1·10⁻⁵", "2·10⁻⁵", "3·10⁻⁵"]):
        out.append(line(left, y(i * 1e-5), left + pw, y(i * 1e-5), "rule"))
        out.append(text(left - 8, y(i * 1e-5) + 5, label, "small", "end"))
    for f in (0, 0.25, 0.5, 0.75, 1):
        out.append(text(x(f * total), top + ph + 20, f"{f:.0%}", "small", "middle"))
    out.append(text(left + pw / 2, height - 6, "progress through training (steps)", "small", "middle"))
    pts = " ".join(f"{x(s):.1f},{y(lr_at(s)):.1f}" for s in range(0, total, 4))
    out.append(f'<polyline points="{pts}" class="heavy"/>\n')
    out.append(text(x(warmup) + 10, y(0.5 * peak), "← warmup: the first 5%", "small"))
    out.append(text(x(0.55 * total), y(lr_at(int(0.55 * total))) - 12, "cosine decay", "small"))
    out.append(text(x(total) - 4, y(0.1 * peak) - 10, "ends at 10%", "small", "end"))
    return svg(width, height, "The learning rate over the distillation run", "".join(out))


def levels():
    """The unfused perceptron plan's 18 dispatches, by dependency level (from plan.py)."""
    from leangrad import Tape, grad
    from leangrad.gpu.plan import plan
    B, n = 256, 16
    t = Tape()
    X, y_ = t.input("X", (B, n)), t.input("y", (B,))
    w, b = t.param("w", (n,)), t.param("b", ())
    d = t.sub(t.sigmoid(t.add(t.matvec(X, w), t.expand(b, (B,)))), y_)
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    dw, db = grad(t, loss, [w, b])
    p = plan(t, [loss, dw, db], fuse=False)
    writer = {dd.buffers[0]: k for k, dd in enumerate(p.dispatches)}
    level: dict[int, int] = {}
    for k, dd in enumerate(p.dispatches):  # the plan is already sorted by level
        level[k] = max([level[writer[a]] + 1 for a in dd.buffers[1:] if a in writer and writer[a] != k], default=0)
    columns = [[p.dispatches[k].kernel for k in sorted(level) if level[k] == L] for L in range(max(level.values()) + 1)]
    names = {"sigmoid": "σ", "sigmoid_back": "σ back", "mattvec_partial": "mattvec"}
    col_w, top, box_h, gap = 74, 30, 28, 8
    width = 10 + len(columns) * col_w
    height = top + max(len(c) for c in columns) * (box_h + gap) + 34
    out = []
    for L, kernels in enumerate(columns):
        cx = 10 + L * col_w
        out.append(text(cx + (col_w - 10) / 2, 18, f"level {L}", "small", "middle"))
        for i, kernel in enumerate(kernels):
            yy = top + i * (box_h + gap)
            out.append(f'<rect x="{cx}" y="{yy}" width="{col_w - 10}" height="{box_h}" class="box"/>\n')
            out.append(text(cx + (col_w - 10) / 2, yy + 19, names.get(kernel, kernel), "mono", "middle")
                       .replace('class="mono"', 'class="mono" style="font-size: 12px"'))
        if L:
            out.append(line(cx - 5, top - 4, cx - 5, height - 30, "thin", ' stroke-dasharray="4 3"'))
    out.append(text(10, height - 8, f"{len(p.dispatches)} dispatches; a dashed line is a barrier "
                    f"({len(columns) - 1} in all). Dispatches in one column never depend on each other.", "small"))
    return svg(width, height, f"The unfused perceptron step: {len(p.dispatches)} dispatches on "
               f"{len(columns)} dependency levels", "".join(out))


def attention():
    """The trained tiny model's attention weights (last layer, first head) on a real phrase."""
    from leangrad import Tape, cpu
    from leangrad import transformer as tf
    f = np.load(ROOT / "python" / "examples" / "work" / "tiny.npz")
    alphabet = [str(c) for c in f["alphabet"]]
    cfg = tf.Config(vocab=len(alphabet), dim=int(f["dim"]), heads=int(f["heads"]),
                    layers=int(f["layers"]), hidden=int(f["hidden"]))
    phrase = "the tape is data"
    chars = tf.Chars("".join(alphabet))
    T = len(phrase)
    t = Tape()
    tf.build(t, cfg, T)
    env = {k: f[k] for k in tf.shapes(cfg)} | {"ids": chars.encode(phrase), "targets": np.zeros(T)}
    values = cpu.run(t, env)
    softmaxes = [i for i, node in enumerate(t.nodes) if node.op == "causal_softmax"]  # layer-major
    weights = values[softmaxes[cfg.heads * (cfg.layers - 1)]]  # last layer, first head
    cell, left, top = 30, 40, 40
    width, height = left + T * cell + 10, top + T * cell + 10
    out = []
    tones = set()
    for j, ch in enumerate(phrase):
        label = "␣" if ch == " " else ch
        out.append(text(left + j * cell + cell / 2 - 1, top - 10, label, "mono", "middle"))
        out.append(text(left - 12, top + j * cell + cell / 2 + 4, label, "mono", "middle"))
    for i in range(T):
        for j in range(T):
            x0, y0 = left + j * cell, top + i * cell
            if j <= i:  # j > i is masked: left empty
                a = max(0.1, float(weights[i, j]) ** 0.6)  # a gentle curve so small weights stay visible
                level = tone_level(float(f"{a:.2f}"))  # none (an outline), 25, 50, 75 % dither, or solid
                tones.add(level)
                paint = {0: 'class="thin"', 100: 'class="solid"'}.get(level, f'fill="url(#attention-tone-{level})"')
                out.append(f'<rect x="{x0}" y="{y0}" width="{cell - 2}" height="{cell - 2}" {paint}/>\n')
    defs = "".join(tone_pattern("attention", level) for level in sorted(tones - {0, 100}))
    return svg(width, height, "Attention weights of the trained tiny model on the text 'the tape is data'", "".join(out), defs)


def read_cost():
    """Numbers one query reads from the cache in one layer, by context length, from the models' config.json."""
    lengths = [2 ** (10 + i / 4) for i in range(41)]
    curves = [
        ("every token", "ink", lambda n: 576 * n),
        ("V3.2: scored, then 2,048", "ink", lambda n: 128 * n + 576 * min(n, 2048)),
        ("V4: blocks of 4, then 1,024", "ink", lambda n: 128 * n / 4 + 512 * (min(n / 4, 1024) + 128)),
        ("V4: blocks of 128", "ink", lambda n: 512 * (n / 128 + 128)),
    ]
    left, right, top, bottom = 60, 490, 16, 280
    x = lambda n: left + (math.log2(n) - 10) / 10 * (right - left)
    y = lambda v: bottom - (math.log10(v) - 4) / 5 * (bottom - top)
    out = []
    for e in range(4, 10):
        out.append(line(left, y(10 ** e), right, y(10 ** e), "rule"))
        out.append(text(left - 8, y(10 ** e) + 4, {4: "10K", 5: "100K", 6: "1M", 7: "10M", 8: "100M", 9: "1B"}[e], "small", "end"))
    for n, label in ((1024, "1K"), (8192, "8K"), (65536, "64K"), (2 ** 20, "1M")):
        out.append(text(x(n), bottom + 20, label, "small", "middle"))
    out.append(text((left + right) / 2, bottom + 40, "tokens in the context", "small", "middle"))
    for label, cls, f in curves:
        points = " L".join(f"{x(n):.1f},{y(f(n)):.1f}" for n in lengths)
        out.append(f'<path d="M{points}" fill="none" class="{cls}"/>\n')
        out.append(text(right + 8, y(f(lengths[-1])) + 4, label, "small"))
    return svg(700, 330, "Numbers read from the cache by one query in one layer, by context length", "".join(out))


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def expert_load():
    """Chapter 24's experts.py: tokens per expert before and after the biases balance them."""
    rng = np.random.default_rng(0)
    N, Z, K, d = 16, 8, 3, 16
    route = rng.standard_normal((d, N + Z))
    drift = rng.standard_normal(d)
    b, loads = np.zeros(N + Z), []
    for step in range(5001):
        p = softmax((rng.standard_normal((1024, d)) + drift) @ route / 2)
        chosen = np.argsort(-(p + b), axis=1)[:, :K]
        share = np.bincount(chosen.ravel(), minlength=N + Z) / 1024
        if step in (0, 5000):
            loads.append(share)
        b[:N] += 0.002 * (2 / N - share[:N])
    out = []
    for k, (share, title) in enumerate(zip(loads, ("before", "after 5,000 steps"))):
        left, base, scale = 20 + k * 345, 200, 180
        out.append(text(left, 16, title, "small"))
        for i, v in enumerate(share):
            cls = "solid" if i < N else "hollow"
            out.append(f'<rect x="{left + i * 13.2:.1f}" y="{base - v * scale:.1f}" width="10.5" height="{v * scale:.1f}" class="{cls}"/>\n')
        out.append(line(left, base, left + 24 * 13.2, base, "rule"))
        out.append(line(left, base - scale * 2 / N, left + N * 13.2 - 3, base - scale * 2 / N, "ink"))
        out.append(text(left + N * 6.6, base + 18, "16 real experts", "small", "middle"))
        out.append(text(left + (N + Z / 2) * 13.2, base + 18, "8 free ones", "small", "middle"))
    out.append(text(20, 246, "Height: the share of tokens that choose the expert. Line: an even share, 0.125.", "small"))
    return svg(700, 256, "Tokens per expert before and after bias balancing", "".join(out))


def gain():
    """Chapter 24's hyper.py: the largest gain of a product of mixing matrices, by depth."""
    rng = np.random.default_rng(0)
    rng.standard_normal((4, 4))  # the matrix hyper.py prints first
    free, held, curves = np.eye(4), np.eye(4), ([1.0], [1.0])
    for _ in range(60):
        z = rng.standard_normal((4, 4))
        free = (np.eye(4) + 0.2 * z) @ free
        m = np.exp(4 * np.eye(4) + z)
        for _ in range(20):
            m /= m.sum(axis=0, keepdims=True)
            m /= m.sum(axis=1, keepdims=True)
        held = m @ held
        curves[0].append(np.linalg.norm(free, 2))
        curves[1].append(np.linalg.norm(held, 2))
    left, right, top, bottom = 50, 500, 16, 230
    x = lambda i: left + i / 60 * (right - left)
    y = lambda v: bottom - (math.log10(v) + 0.1) / 2.1 * (bottom - top)
    out = []
    for v in (1, 10, 100):
        out.append(line(left, y(v), right, y(v), "rule"))
        out.append(text(left - 8, y(v) + 4, f"{v}×", "small", "end"))
    for i in (0, 20, 40, 60):
        out.append(text(x(i), bottom + 20, str(i), "small", "middle"))
    out.append(text((left + right) / 2, bottom + 40, "layers", "small", "middle"))
    for c, cls, label in ((curves[0], "ink", "nothing holds it"), (curves[1], "thin", "doubly stochastic")):
        out.append(f'<path d="M{" L".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c))}" fill="none" class="{cls}"/>\n')
        out.append(text(right + 8, y(c[-1]) + 4, label, "small"))
    return svg(660, 280, "Largest gain of the product of mixing matrices, by depth", "".join(out))


# Pairs of the first 10,000 chat questions, by the similarity of the pair (the mean of
# its bin of width 0.1): the share MinHash finds, over 40 draws of the hash functions.
MINHASH_FOUND = [(0.130, 0.006), (0.232, 0.046), (0.343, 0.226), (0.423, 0.428), (0.521, 0.693),
                 (0.648, 0.938), (0.748, 1.0), (0.858, 1.0), (0.936, 1.0)]


def bands():
    """1 - (1 - s^4)^16, the chance that two texts of similarity s are compared,
    with the shares measured on real questions."""
    width, height = 680, 320
    left, top, pw, ph = 56, 16, 590, 240
    x = lambda s: left + pw * s  # noqa: E731
    y = lambda p: top + ph * (1 - p)  # noqa: E731
    out = [line(left, y(0), left + pw, y(0), "thin"), line(left, y(0), left, y(1), "thin")]
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(text(x(v), y(0) + 20, f"{v:g}", "small", "middle"))
    for v in (0, 0.5, 1.0):
        out.append(text(left - 8, y(v) + 4, f"{v:g}", "small", "end"))
    out.append(line(x(0.7), y(0), x(0.7), y(1), "thin", ' stroke-dasharray="5 4"'))
    out.append(text(x(0.7) + 8, y(0.42), "from here on, a copy", "small"))
    curve = " ".join(f"{x(s):.1f},{y(1 - (1 - s**4) ** 16):.1f}" for s in np.linspace(0, 1, 101))
    out.append(f'<polyline points="{curve}" class="ink"/>\n')
    out += [dot(x(s), y(p), "solid") for s, p in MINHASH_FOUND]
    out.append(text(x(0.47), y(0.72), "1 − (1 − s⁴)¹⁶", "", "end"))
    out.append(text(x(0.33), y(0.30), "measured", "link", "end"))
    out.append(text(left + pw / 2, height - 10, "similarity s of two texts", "small", "middle"))
    out.append(text(left + 8, top + 6, "chance of being compared", "small"))
    return svg(width, height, "Chance that MinHash compares two texts, against their similarity", "".join(out))


# python/llm/quantize.py on the fully fine-tuned model of chapter 29 (seed 0), accuracy in %.
QUANTIZED = {"bits": [2, 3, 4, 5, 6, 8, 16], "yes/no": [47.1, 76.9, 79.9, 79.7, 79.6, 79.6, 79.3],
             "choice": [13.3, 97.4, 98.8, 98.9, 98.9, 98.9, 98.9], "score": [56.8, 65.5, 65.9, 65.9, 65.5, 65.5, 65.9],
             "unseen task": [13.7, 36.0, 56.0, 60.8, 68.1, 65.8, 65.4]}


def bits():
    """Accuracy on four kinds of decisions as the weights lose bits."""
    width, height = 680, 340
    left, top, pw, ph = 56, 20, 500, 260
    n = QUANTIZED["bits"]
    x = lambda i: left + 20 + (pw - 40) * i / (len(n) - 1)  # noqa: E731  (evenly spaced: 16 is far away)
    y = lambda v: top + ph * (1 - v / 100)  # noqa: E731
    out = [line(left, y(v), left + pw, y(v), "rule") for v in (25, 50, 75, 100)]
    out.append(line(left, y(0), left + pw, y(0), "thin"))
    out += [text(left - 8, y(v) + 4, f"{v}%", "small", "end") for v in (0, 25, 50, 75, 100)]
    out += [text(x(i), y(0) + 20, str(b), "small", "middle") for i, b in enumerate(n)]
    for name in ("yes/no", "choice", "score", "unseen task"):
        own = name == "unseen task"
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(QUANTIZED[name]))
        out.append(f'<polyline points="{points}" class="{"heavy" if own else "thin"}"/>\n')
        out += [dot(x(i), y(v), "solid" if own else "hollow", 3.5) for i, v in enumerate(QUANTIZED[name])]
        # "score" and "unseen task" end at almost the same height: move their labels apart.
        offset = {"score": -4, "unseen task": 14}.get(name, 4)
        out.append(text(left + pw - 8, y(QUANTIZED[name][-1]) + offset, name, "small link" if own else "small"))
    out.append(text(left + pw / 2, height - 10, "bits per weight (plus half a bit for the scales)", "small", "middle"))
    return svg(width, height, "Accuracy against bits per weight for three trained tasks and an unseen one", "".join(out))


def figures() -> dict:
    """Every figure of the book: its name, and the function that draws it."""
    found = {"descent": descent, "roofline": roofline, "gemm-speed": gemm, "schedule": schedule,
             "levels": levels, "attention": attention, "read-cost": read_cost,
             "expert-load": expert_load, "gain": gain, "bands": bands, "bits": bits} | DIAGRAMS
    for path in sorted(HERE.glob("part*.py")):
        found |= importlib.import_module(path.stem).FIGURES
    return found


def main() -> int:
    every = figures()
    chosen = sys.argv[1:] or list(every)
    for name in chosen:
        (HERE / f"{name}.svg").write_text(every[name]())
    print(f"site/figures: {len(chosen)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
