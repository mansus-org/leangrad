"""The figures of the programs in Part I (chapters 1 to 7): each draws what a
program in python/mine/ computes, loaded from the chapter by programs.load."""

from __future__ import annotations

import math

import numpy as np

import programs
from diagrams import Fig

FIGURES: dict = {}


def figure(function):
    FIGURES[function.__name__.replace("_", "-")] = function
    return function


class Plot:
    """Axes inside a Fig: data coordinates in, pixels out."""

    def __init__(self, fig, left, top, width, height, xs, ys):
        self.fig, self.left, self.top, self.width, self.height, self.xs, self.ys = fig, left, top, width, height, xs, ys

    def x(self, v):
        return self.left + self.width * (v - self.xs[0]) / (self.xs[1] - self.xs[0])

    def y(self, v):
        return self.top + self.height * (1 - (v - self.ys[0]) / (self.ys[1] - self.ys[0]))

    def axes(self, xticks=(), yticks=(), xfmt="{:g}", yfmt="{:g}", grid=True):
        f = self.fig
        for v in yticks:
            f.line(self.left, self.y(v), self.left + self.width, self.y(v), "rule" if grid else "thin")
            f.text(self.left - 8, self.y(v) + 4, yfmt.format(v), "small", "end")
        for v in xticks:
            f.line(self.x(v), self.top, self.x(v), self.top + self.height, "rule") if grid else None
            f.text(self.x(v), self.top + self.height + 18, xfmt.format(v), "small")
        f.line(self.left, self.top + self.height, self.left + self.width, self.top + self.height, "thin")
        f.line(self.left, self.top, self.left, self.top + self.height, "thin")

    def curve(self, xs, ys, cls="ink"):
        points = " ".join(f"{self.x(a):.1f},{self.y(b):.1f}" for a, b in zip(xs, ys))
        self.fig.add(f'<polyline points="{points}" class="{cls}"/>\n')

    def dot(self, a, b, cls="solid", r=5):
        self.fig.add(f'<circle cx="{self.x(a):.1f}" cy="{self.y(b):.1f}" r="{r}" class="{cls}"/>\n')

    def segment(self, a1, b1, a2, b2, cls="thin"):
        self.fig.line(round(self.x(a1), 1), round(self.y(b1), 1), round(self.x(a2), 1), round(self.y(b2), 1), cls)

    def text(self, a, b, s, cls="small", anchor="middle", dx=0, dy=0):
        self.fig.text(round(self.x(a) + dx, 1), round(self.y(b) + dy, 1), s, cls, anchor)


@figure
def c01_squares():
    mod = programs.load("squares.py", upto=1)
    f = Fig("c01-squares", 680, 300, "The squared and the absolute cost of an error, with the pull of each at an error of 0.4")
    p = Plot(f, 60, 20, 580, 230, (-1.4, 1.4), (0, 2))
    p.axes((-1, -0.5, 0, 0.5, 1), (0, 0.5, 1, 1.5, 2), "{:g}", "{:g}")
    f.text(350, 286, "error (prediction − target)", "small")
    e = np.linspace(-1.4, 1.4, 281)
    p.curve(e, mod.costs["squared"](e), "heavy")
    p.curve(e, mod.costs["absolute"](e), "ink")
    p.text(1.25, 1.55, "squared", "link", "end", dx=-4)
    p.text(-1.0, 1.35, "absolute", "link")
    at = 0.4
    for name, cls in (("squared", "heavy"), ("absolute", "ink")):
        cost, slope = mod.costs[name], mod.pull(mod.costs[name], at)
        p.dot(at, cost(at), "solid" if name == "squared" else "hollow")
        if name == "squared":
            p.segment(at - 0.25, cost(at) - 0.25 * slope, at + 0.3, cost(at) + 0.3 * slope, "thin")
        p.text(at + 0.1, cost(at) + (0.2 if name == "absolute" else -0.08), f"pull {slope:.1f}", "small", "start", dx=10, dy=4 if name == "squared" else -6)
    return f.svg()


@figure
def c01_xor():
    mod = programs.load("layers.py", upto=1)
    f = Fig("c01-xor", 680, 300, "The four XOR inputs, and the same four points in the features of the hidden neurons")
    answer = np.round(mod.answer(mod.X)).astype(int)

    def panel(left, title, points, xlabel, ylabel):
        p = Plot(f, left, 40, 220, 200, (-0.25, 1.25), (-0.25, 1.25))
        p.axes((0, 1), (0, 1), grid=True)
        f.text(left + 110, 22, title, "small")
        f.text(left + 110, 284, xlabel, "small")
        f.text(left - 40, 140, ylabel, "small")
        return p

    left = panel(60, "the inputs", None, "x₁", "x₂")
    for (a, b), r in zip(mod.X, answer):
        left.dot(a, b, "solid" if r else "hollow", 7)
    right = panel(400, "the hidden features", None, "either", "both")
    h = mod.hidden(mod.X)
    for (a, b), r in zip(h, answer):
        right.dot(a, b, "solid" if r else "hollow", 7)
    right.segment(0.5, 0, 1.25, 0.75, "heavy")
    right.text(1.0, 0.63, "answer = 0.5", "small", "end", dx=-10)
    right.text(1.0, 0, "(0, 1) and (1, 0)", "small", "middle", dy=30)
    right.text(0, 0, "(0, 0)", "small", "start", dx=10, dy=-10)
    right.text(1, 1, "(1, 1)", "small", "end", dx=-12, dy=4)
    left.text(0, 0, "", "small")
    return f.svg()


@figure
def c02_stepsize():
    mod = programs.load("stepsize.py", upto=2)
    f = Fig("c02-stepsize", 680, 300, "The first ten steps of gradient descent at five learning rates, on a parabola with its minimum at 3")
    for left, ys, rates, title in ((60, (-0.5, 6.5), (0.1, 0.5, 0.9), "below the edge"), (390, (-17, 20), (1.0, 1.1), "at the edge and above it")):
        p = Plot(f, left, 40, 230, 200, (0, 10), ys)
        p.axes((0, 2, 4, 6, 8, 10), (0, 3, 6) if ys[1] < 7 else (-15, 0, 15))
        f.text(left + 125, 22, title, "small")
        f.text(left + 125, 284, "step", "small")
        p.segment(0, 3, 10, 3, "thin")
        for lr in rates:
            path = mod.descend(lr)
            p.curve(range(11), path, "heavy" if lr in (0.5, 1.1) else "ink")
            for k, w in enumerate(path):
                p.dot(k, w, "solid" if lr in (0.5, 1.1) else "hollow", 3)
            at = {0.1: (10, path[10], 4 + 14), 0.5: (1, 3, 4 - 10), 0.9: (1, path[1], 4 - 10)}.get(lr, (10, path[10], 4))
            p.text(at[0], at[1], f"lr {lr:g}", "small link", "start" if at[0] == 10 else "middle", dx=8 if at[0] == 10 else 24, dy=at[2])
    return f.svg()


@figure
def c02_saddle():
    mod = programs.load("saddle.py", upto=2)
    f = Fig("c02-saddle", 680, 300, "Distance from a saddle along its two axes during descent, and the chance that a random flat point is a minimum")
    path = mod.descend([1.0, 1e-6])
    p = Plot(f, 60, 40, 270, 200, (0, 100), (-10, 2))
    p.axes((0, 25, 50, 75, 100), (-10, -5, 0), "{:g}", "1e{:g}")
    f.text(195, 22, "distance from the saddle", "small")
    f.text(195, 284, "step", "small")
    steps = range(len(path))
    p.curve(steps, np.log10(np.abs(path[:, 0])), "heavy")
    p.curve(steps, np.log10(np.abs(path[:, 1])), "ink")
    p.text(60, np.log10(abs(path[60, 0])), "|x|", "small link", dx=14, dy=-8)
    p.text(75, np.log10(abs(path[75, 1])), "|y|", "small link", "end", dx=-10, dy=4)
    rng = np.random.default_rng(0)
    q = Plot(f, 410, 40, 250, 200, (0.5, 4.5), (0, 55))
    q.axes((1, 2, 3, 4), (0, 25, 50), "{:g}", "{:g}%")
    f.text(535, 22, "chance that all n directions go up", "small")
    f.text(535, 284, "n directions", "small")
    for n in (1, 2, 3, 4):
        chance, coins = 100 * mod.chance_all_up(n, rng), 100 * 0.5 ** n
        f.add(f'<rect x="{q.x(n) - 14:.1f}" y="{q.y(chance):.1f}" width="28" height="{q.y(0) - q.y(chance):.1f}" class="solid"/>\n')
        q.dot(n + 0.42, coins, "hollow", 5)
        q.text(n, chance, f"{chance:.1f}%", "small", dy=-6)
    q.text(4.5, 40, "● random flat points", "small", "end")
    q.text(4.5, 33, "○ fair coins", "small", "end")
    return f.svg()


@figure
def c03_angle():
    mod = programs.load("angle.py", upto=3)
    f = Fig("c03-angle", 680, 230, "Four pairs of 2-d vectors with the angle between them and their cosine similarity")
    unit = 25
    for i, (name, (x, y)) in enumerate(mod.pairs.items()):
        cx, cy = 80 + i * 165, 90
        f.line(cx - 75, cy, cx + 75, cy, "rule")
        f.line(cx, cy - 75, cx, cy + 75, "rule")
        f.arrow(cx, cy, cx + unit * x[0], cy - unit * x[1], "ink")
        f.arrow(cx, cy, cx + unit * y[0], cy - unit * y[1], "thin")
        theta = np.degrees(abs(mod.turn(y) - mod.turn(x)))
        similarity = np.dot(x, y) / (mod.length(x) * mod.length(y))
        f.text(cx, 190, name, "small link")
        f.text(cx, 208, f"θ = {theta:.0f}°, cosine {similarity:.3f}".replace("-", "−"), "small")
        f.text(cx + unit * x[0] + (-10 if i == 0 else 8 if x[0] >= 0 else -8), cy - unit * x[1] + (4 if i == 0 else 14 if x[1] <= 0 else -6), "x", "mono", "middle")
        f.text(cx + unit * y[0] + (8 if y[0] >= 0 else -8), cy - unit * y[1] + (14 if y[1] <= 0 else -6), "y", "mono", "middle")
    return f.svg()


@figure
def c06_gaps():
    mod = programs.load("floatgaps.py", upto=6)
    f = Fig("c06-gaps", 680, 300, "The gap between neighbouring float32 values against the value, on log axes")
    p = Plot(f, 70, 20, 570, 230, (0, 27), (-8, 1))
    p.axes((0, 5, 10, 15, 20, 25), (-6, -3, 0), "2^{:g}", "1e{:g}")
    f.text(355, 286, "value", "small")
    f.text(34, 140, "gap", "small")
    values = np.logspace(0, 27 * math.log10(2), 400, base=10)
    p.curve(np.log2(values), np.log10([mod.gap(v) for v in values]), "heavy")
    p.curve([0, 27], [np.log10(2.0 ** -23), np.log10(2.0 ** -23) + 27 * math.log10(2)], "rule")
    p.text(26, -6.6, "dotted: 2⁻²³ times the value", "small", "end")
    for e in (0, 10, 26):
        p.dot(e, np.log10(mod.gap(2.0 ** e)), "hollow", 4)
        p.text(e, np.log10(mod.gap(2.0 ** e)), f"{mod.gap(2.0 ** e):.3g}", "small", "start", dx=8, dy=20)
    return f.svg()


@figure
def c06_sums():
    mod = programs.load("compare.py", upto=6)
    f = Fig("c06-sums", 680, 300, "The relative error of a float32 sum against the number of terms, with the two estimates")
    p = Plot(f, 70, 20, 570, 230, (1, 6), (-10, 0))
    p.axes((1, 2, 3, 4, 5, 6), (-10, -8, -6, -4, -2, 0), "1e{:g}", "1e{:g}")
    f.text(355, 286, "number of terms n", "small")
    f.text(34, 140, "error", "small")
    ns = np.unique(np.logspace(1, 6, 21).astype(int))
    rng = np.random.default_rng(0)
    errors = [mod.sum_error(int(n), rng) for n in ns]
    p.curve(np.log10(ns), np.log10(ns * 6e-8), "rule")
    p.curve(np.log10(ns), np.log10(ns ** 0.5 * 6e-8), "rule")
    p.text(5.9, np.log10(6e5 * 6e-8), "n·6e-8", "small", "end", dy=-8)
    p.text(5.9, np.log10(1e3 * 6e-8) - 0.15, "√n·6e-8", "small", "end", dy=-8)
    p.curve(np.log10(ns), np.log10(errors), "heavy")
    for n, e in zip(ns, errors):
        p.dot(np.log10(n), np.log10(e), "solid", 3.5)
    return f.svg()


@figure
def c07_nolines():
    mod = programs.load("nolines.py", upto=7)
    f = Fig("c07-nolines", 680, 300, "How many XOR rows each of a million random neurons answers right")
    rng = np.random.default_rng(0)
    right = mod.rows_right(*rng.normal(0, 3, (3, 1_000_000)))
    counts = [int((right == k).sum()) for k in range(5)]
    p = Plot(f, 90, 20, 540, 230, (-0.6, 4.6), (0, 800_000))
    p.axes((0, 1, 2, 3, 4), (0, 200_000, 400_000, 600_000, 800_000), "{:g}", "{:,}")
    f.text(360, 286, "rows answered right", "small")
    for k, c in enumerate(counts):
        if c:
            f.add(f'<rect x="{p.x(k) - 30:.1f}" y="{p.y(c):.1f}" width="60" height="{p.y(0) - p.y(c):.1f}" class="solid"/>\n')
        p.text(k, c, f"{c:,}", "small", dy=-6)
    return f.svg()


@figure
def c07_twins():
    mod = programs.load("twins.py", upto=7)
    f = Fig("c07-twins", 680, 300, "The loss of the XOR network over 2,000 steps from equal and from random hidden neurons")
    p = Plot(f, 70, 20, 560, 230, (0, 2000), (0, 0.35))
    p.axes((0, 500, 1000, 1500, 2000), (0, 0.1, 0.2, 0.3))
    f.text(350, 286, "step", "small")
    for name, start in mod.starts().items():
        losses = mod.train(start)[1]
        equal = "equal" in name
        p.curve(range(len(losses)), losses, "heavy" if equal else "ink")
        p.text(1000, losses[1000], name, "small link", dy=-10 if equal else -10)
    return f.svg()
