"""The figures of the programs in Part III, chapters 17 to 24: each draws what a
program in python/mine/ computes, loaded from the chapter by programs.load."""

from __future__ import annotations

import numpy as np

import programs
from diagrams import Fig


def curve(points, cls="ink") -> str:
    return f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" class="{cls}"/>\n'


def dot(x, y, cls="solid", r=4.5) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>\n'


def scale(lo, hi, a, b):
    """A function that maps lo..hi onto a..b."""
    return lambda v: a + (v - lo) / (hi - lo) * (b - a)


def axes(f: Fig, left, top, right, bottom, xticks, yticks, x, y, xlabel="", ylabel="") -> None:
    """Gridlines at the y ticks, labels at both kinds of ticks. Ticks are (value, label)."""
    for v, label in yticks:
        f.line(left, y(v), right, y(v), "rule")
        f.text(left - 8, y(v) + 4, label, "small", "end")
    f.line(left, bottom, right, bottom, "thin")
    for v, label in xticks:
        f.line(x(v), bottom, x(v), bottom + 4, "thin")
        f.text(x(v), bottom + 20, label, "small")
    if xlabel:
        f.text((left + right) / 2, bottom + 40, xlabel, "small")
    if ylabel:
        f.text(left - 40, top - 26, ylabel, "small", "start")


def baseline() -> str:
    m = programs.load("logderiv.py", upto=17)
    f = Fig("c17-baseline", 680, 320, "Two histograms of the sampled estimate of one gradient entry, with and without a baseline")
    left, right = 40, 650
    x = scale(-0.7, 0.4, left, right)
    for row, (b, label, cls) in enumerate(((0.0, "no baseline", "hollow"), (m.p @ m.r, "baseline: the average reward", "solid"))):
        top, base = 34 + row * 140, 34 + row * 140 + 100
        est = np.array([m.estimate(100, b)[0] for _ in range(2000)])
        counts, edges = np.histogram(est, bins=np.linspace(-0.7, 0.4, 37))
        f.text(left, top - 6, label, "small", "start")
        for c, a, e in zip(counts, edges, edges[1:]):
            f.add(f'<rect x="{x(a):.1f}" y="{base - c / 6:.1f}" width="{x(e) - x(a) - 1:.1f}" height="{c / 6:.1f}" class="{cls}"/>\n')
        f.line(left, base, right, base, "thin")
        f.line(x(m.exact[0]), top, x(m.exact[0]), base + 4, "heavy")
    f.text(x(m.exact[0]), 14, f"exact: {m.exact[0]:.3f}", "small")
    for v in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4):
        f.text(x(v), 34 + 140 + 100 + 20, f"{v:.1f}", "small")
    return f.svg()


def dictionary() -> str:
    m = programs.load("dictionary.py", upto=19)
    f = Fig("c19-dictionary", 680, 260, "The weight on the matching key and the size of the answer's change, as the sharpness grows")
    sharp = np.linspace(0, 6, 121)
    weight = [m.weights(s)[2] for s in sharp]
    change = [abs(m.slope(s)) for s in sharp]
    for k, (data, title, top_value, ticks) in enumerate(((weight, "weight on the matching key", 1.0, (0, 0.5, 1)),
                                                         (change, "change in the answer per nudge of another key", 3.0, (0, 1, 2, 3)))):
        left, right, top, bottom = 50 + k * 345, 320 + k * 345, 40, 200
        x, y = scale(0, 6, left, right), scale(0, top_value, bottom, top)
        axes(f, left, top, right, bottom, [(v, str(v)) for v in (0, 2, 4, 6)], [(v, f"{v:g}") for v in ticks], x, y, "sharpness")
        f.text(left - 50, top - 22, title, "small", "start")
        f.add(curve([(x(s), y(v)) for s, v in zip(sharp, data)], "heavy"))
    return f.svg()


def schedule() -> str:
    m = programs.load("schedule.py", upto=20)
    f = Fig("c20-schedule", 680, 280, "The learning rate of chapter 20's run: warmup, then a cosine to a tenth of the peak")
    left, right, top, bottom = 70, 650, 30, 220
    x, y = scale(0, 600, left, right), scale(0, 0.0033, bottom, top)
    axes(f, left, top, right, bottom, [(v, str(v)) for v in (0, 100, 200, 300, 400, 500, 600)],
         [(v, f"{v:.4f}") for v in (0, 0.001, 0.002, 0.003)], x, y, "step")
    steps = range(0, 601)
    f.add(curve([(x(s), y(m.lr_at(s))) for s in steps], "heavy"))
    for s, dx, dy in ((1, 12, -10), (30, 14, -8), (300, 14, -10), (600, -12, -14)):
        f.add(dot(x(s), y(m.lr_at(s))))
        f.text(x(s) + dx, y(m.lr_at(s)) + dy, f"step {s}", "small", "start" if dx > 0 else "end")
    return f.svg()


def jitter() -> str:
    m = programs.load("jitter.py", upto=21)
    f = Fig("c21-jitter", 680, 300, "Distance from the minimum with noisy gradients: a fixed learning rate levels off, a cosine keeps closing in")
    left, right, top, bottom = 50, 520, 50, 240
    x, y = scale(0, 1000, left, right), scale(0, 0.4, bottom, top)
    axes(f, left, top, right, bottom, [(v, str(v)) for v in (0, 250, 500, 750, 1000)],
         [(v, f"{v:.1f}") for v in (0, 0.1, 0.2, 0.3, 0.4)], x, y, "step")
    f.text(left + 40, top - 16, "typical distance from the minimum", "small", "start")
    fixed, cosine = m.distance(lambda s: 0.1), m.distance(m.lr_at)
    for data, cls, label in ((fixed, "ink", "fixed rate 0.1"), (cosine, "heavy", "cosine, 0.1 to 0.01")):
        f.add(curve([(x(i + 1), y(v)) for i, v in enumerate(data)], cls))
        f.text(right + 8, y(data[-1]) + 4, label, "small", "start")
    return f.svg()


def heldout() -> str:
    m = programs.load("heldout.py", upto=21)
    f = Fig("c21-heldout", 680, 290, "Loss on the fitted text and on unseen text as the context grows")
    left, right, top, bottom = 50, 500, 50, 230
    x, y = scale(0, 3, left + 20, right - 20), scale(1, 3.5, bottom, top)
    axes(f, left, top, right, bottom, [(v, str(v)) for v in range(4)], [(v, f"{v:g}") for v in (1, 1.5, 2, 2.5, 3, 3.5)],
         x, y, "characters of context", "nats per character")
    found = [m.losses(order) for order in range(4)]
    for k, (cls, dot_cls, label) in enumerate((("ink", "solid", "the text it was fitted to"), ("heavy", "hollow", "text it never saw"))):
        pts = [(x(order), y(found[order][k])) for order in range(4)]
        f.add(curve(pts, cls))
        for px, py in pts:
            f.add(dot(px, py, dot_cls))
        f.text(right + 8, pts[-1][1] + 4, label, "small", "start")
    return f.svg()


def batching() -> str:
    m = programs.load("decodecost.py", upto=22)
    f = Fig("c22-batching", 680, 270, "Tokens per second against the number of requests decoded together, in all and for each")
    batch = np.arange(1, 65)
    for k, (title, data, top_value, ticks) in enumerate((("tokens per second, in all", [m.rate(b) for b in batch], 1400, (0, 500, 1000)),
                                                         ("tokens per second, for each request", [m.rate(b) / b for b in batch], 50, (0, 20, 40)))):
        left, right, top, bottom = 60 + k * 345, 320 + k * 345, 44, 204
        x, y = scale(0, 64, left, right), scale(0, top_value, bottom, top)
        axes(f, left, top, right, bottom, [(v, str(v)) for v in (1, 16, 32, 48, 64)], [(v, f"{v:,}") for v in ticks], x, y, "requests")
        f.text(left - 50, top - 22, title, "small", "start")
        f.add(curve([(x(b), y(v)) for b, v in zip(batch, data)], "heavy"))
        f.line(x(28), top, x(28), bottom, "rule")
        f.text(x(28), top - 2, "28", "small")
    return f.svg()


def window() -> str:
    m = programs.load("window.py", upto=23)
    cell, left, top = 30, 80, 44
    f = Fig("c23-window", 680, 230, "The positions that notice a change to token 0, after each of four layers, with a window of 3")
    for t in range(m.T):
        f.text(left + t * cell + cell / 2, top - 10, str(t), "small")
    f.text(left - 10, top - 10, "position", "small", "end")
    for row, positions in enumerate(m.noticed()):
        f.text(left - 10, top + row * cell + cell / 2 + 5, f"layer {row + 1}", "small", "end")
        for t in range(m.T):
            cls = "solid" if t in positions else "soft"
            f.add(f'<rect x="{left + t * cell + 1}" y="{top + row * cell + 1}" width="{cell - 2}" height="{cell - 2}" class="{cls}"/>\n')
    f.text(left, top + 4 * cell + 24, "solid: the vector at this position is different when token 0 is", "small", "start")
    return f.svg()


def accept() -> str:
    m = programs.load("accept.py", upto=24)
    f = Fig("c24-accept", 680, 300, "Tokens per run of the big model against the number of guesses, for two acceptance rates")
    left, right, top, bottom = 50, 520, 50, 240
    x, y = scale(0, 12, left, right), scale(0, 10.5, bottom, top)
    axes(f, left, top, right, bottom, [(v, str(v)) for v in (0, 2, 4, 6, 8, 10, 12)], [(v, str(v)) for v in (0, 2, 4, 6, 8, 10)],
         x, y, "guesses per run", "tokens per run")
    for alpha, cls in ((0.85, "ink"), (0.9, "heavy")):
        guesses = np.arange(0, 13)
        f.add(curve([(x(g), y(m.per_run(alpha, g))) for g in guesses], cls))
        f.line(left, y(1 / (1 - alpha)), right, y(1 / (1 - alpha)), "rule")
        f.text(right + 8, y(m.per_run(alpha, 12)) + 4, f"α = {alpha}", "small", "start")
        f.text(left + 6, y(1 / (1 - alpha)) - 6, f"limit {1 / (1 - alpha):.2f}", "small", "start")
    return f.svg()


FIGURES: dict = {"c17-baseline": baseline, "c19-dictionary": dictionary, "c20-schedule": schedule,
                "c21-jitter": jitter, "c21-heldout": heldout, "c22-batching": batching,
                "c23-window": window, "c24-accept": accept}
