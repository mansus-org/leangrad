"""The figures of the programs in Part II (chapters 8 to 16): each draws what a
program in python/mine/ computes, loaded from the chapter by programs.load."""

from __future__ import annotations

import math

import numpy as np

import programs
from diagrams import Fig

FIGURES: dict = {}


def figure(name):
    def register(draw):
        FIGURES[name] = draw
        return draw
    return register


def dot(f, x, y, cls="solid", r=4.5):
    f.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>\n')


def polyline(f, points, cls="heavy"):
    f.add(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" class="{cls}"/>\n')


def rect(f, x, y, w, h, cls="solid"):
    f.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" class="{cls}"/>\n')


@figure("c08-lines")
def lines() -> str:
    p = programs.load("lines.py", upto=8)
    ks = (1, 2, 4, 8, 16, 32, 64)
    added = {k: len(range(0, p.n, k)) for k in ks}
    read = {k: p.lines_read(k) for k in ks}
    f = Fig("c08-lines", 680, 316, "Numbers added and cache lines read when adding every k-th float")
    left, right, top, row = 70, 620, 44, 32
    x = lambda share: left + (right - left) * share  # noqa: E731
    rect(f, left, 12, 14, 12, "hollow")
    f.text(left + 22, 23, "numbers added", "small", "start")
    rect(f, left + 150, 12, 14, 12, "solid")
    f.text(left + 172, 23, "lines read", "small", "start")
    for tick in (0, 0.25, 0.5, 0.75, 1):
        f.line(x(tick), top - 6, x(tick), top + row * len(ks), "rule")
        f.text(x(tick), top + row * len(ks) + 16, f"{tick:.0%}", "small")
    for i, k in enumerate(ks):
        y = top + i * row
        f.text(left - 10, y + 17, f"k = {k}", "small", "end")
        rect(f, left, y + 3, x(added[k] / added[1]) - left, 11, "hollow")
        rect(f, left, y + 15, x(read[k] / read[1]) - left, 11, "solid")
    f.text((left + right) / 2, top + row * len(ks) + 36, "share of what k = 1 does", "small")
    return f.svg()


def frame(f, box, x, y, xticks, yticks, xlabel, ylabel):
    """Gridlines, tick labels and axis titles; x and y map a value to a pixel."""
    left, top, right, bottom = box
    for value, label in xticks:
        f.line(x(value), top, x(value), bottom, "rule")
        f.text(x(value), bottom + 18, label, "small")
    for value, label in yticks:
        f.line(left, y(value), right, y(value), "rule")
        f.text(left - 8, y(value) + 4, label, "small", "end")
    f.text((left + right) / 2, bottom + 40, xlabel, "small")
    mid = (top + bottom) / 2
    f.add(f'<text x="16" y="{mid:g}" class="small" text-anchor="middle" transform="rotate(-90 16 {mid:g})">{ylabel}</text>\n')


@figure("c09-brent")
def brent() -> str:
    p = programs.load("brent.py", upto=9)
    procs = [2 ** i for i in range(11)]
    box = (70, 20, 650, 300)
    x = lambda P: box[0] + (box[2] - box[0]) * math.log2(P) / 10  # noqa: E731
    y = lambda t: box[3] - (box[3] - box[1]) * (math.log10(t) - 1) / 2  # noqa: E731
    f = Fig("c09-brent", 680, 350, "Time to finish a random graph on P processors, between Brent's bounds")
    frame(f, box, x, y, [(P, str(P)) for P in procs[::2]], [(10, "10"), (100, "100"), (1000, "1,000")],
          "processors P", "time")
    polyline(f, [(x(P), y(max(p.work / P, p.span))) for P in procs], "thin")
    polyline(f, [(x(P), y(p.work / P + p.span)) for P in procs], "ink")
    for P in procs:
        dot(f, x(P), y(p.finish(P)))
    f.text(x(2) + 6, y(p.work / 2 + p.span) - 10, "W/P + S", "small", "start")
    f.text(x(1.5), y(40), "max(W/P, S)", "small", "start")
    f.text(x(256), y(p.span) + 18, f"span {p.span}", "small", "middle")
    return f.svg()


@figure("c09-amdahl")
def amdahl() -> str:
    p = programs.load("amdahl.py", upto=9)
    fractions = (0.001, 0.01, 0.05, 0.2)
    box = (70, 20, 600, 300)
    x = lambda P: box[0] + (box[2] - box[0]) * math.log10(P) / math.log10(2560)  # noqa: E731
    y = lambda s: box[3] - (box[3] - box[1]) * math.log10(s) / 3  # noqa: E731
    f = Fig("c09-amdahl", 680, 350, "Amdahl's law: speedup against processors for four sequential fractions")
    frame(f, box, x, y, [(1, "1"), (10, "10"), (100, "100"), (1000, "1,000")],
          [(1, "1"), (10, "10"), (100, "100"), (1000, "1,000")], "processors P", "speedup")
    grid = [10 ** (i / 20) * 1 for i in range(0, int(20 * math.log10(2560)) + 1)] + [2560]
    for fr in fractions:
        polyline(f, [(x(P), y(p.speedup(fr, P))) for P in grid], "heavy" if fr == 0.05 else "ink")
        f.text(x(2560) + 8, y(p.speedup(fr, 2560)) + 4, f"{fr:.1%}".replace(".0%", "%"), "small", "start")
    f.text(box[2] + 8, box[1] - 4, "sequential", "small", "start")
    return f.svg()


@figure("c09-little")
def little() -> str:
    p = programs.load("little.py", upto=9)
    box = (70, 20, 650, 300)
    x = lambda n: box[0] + (box[2] - box[0]) * math.log10(n) / 4  # noqa: E731
    y = lambda b: box[3] - (box[3] - box[1]) * (math.log10(b) + 1) / 3.5  # noqa: E731
    f = Fig("c09-little", 680, 350, "Bandwidth against reads in flight for a memory with 500 ns latency")
    frame(f, box, x, y, [(1, "1"), (10, "10"), (100, "100"), (1000, "1,000"), (10000, "10,000")],
          [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")], "64-byte reads in flight", "GB/s")
    grid = [10 ** (i / 20) for i in range(0, 81)]
    polyline(f, [(x(n), y(p.bandwidth(n))) for n in grid])
    knee = p.wanted * p.latency / p.line
    for n in (1, 64, 1024, knee):
        dot(f, x(n), y(p.bandwidth(n)), "hollow" if n != knee else "solid")
    f.text(x(1) + 6, y(p.bandwidth(1)) - 28, f"{p.bandwidth(1):.1f} GB/s", "small", "start")
    f.text(x(knee) - 10, y(p.wanted) - 12, f"{math.ceil(knee):,} reads: {p.wanted:.0f} GB/s", "small", "end")
    return f.svg()


@figure("c10-occupancy")
def occupancy() -> str:
    p = programs.load("occupancy.py", upto=10)
    box = (70, 20, 640, 280)
    x = lambda r: box[0] + (box[2] - box[0]) * r / 256  # noqa: E731
    y = lambda share: box[3] - (box[3] - box[1]) * share  # noqa: E731
    f = Fig("c10-occupancy", 680, 350, "Share of the time a compute unit computes, against the registers a kernel needs")
    frame(f, box, x, y, [(r, str(r)) for r in (0, 64, 128, 192, 256)],
          [(s, f"{s:.0%}") for s in (0, 0.25, 0.5, 0.75, 1)], "vector registers a kernel needs", "busy")
    points = []
    for r in range(8, 257):
        points += [(x(r), y(p.busy(r)))] if not points else [(x(r), points[-1][1]), (x(r), y(p.busy(r)))]
    polyline(f, points)
    for r, dx in ((32, 8), (60, 8), (130, 8)):
        dot(f, x(r), y(p.busy(r)))
        f.text(x(r) + dx, y(p.busy(r)) - 10, f"{r}: {p.busy(r):.0%}", "small", "start")
    return f.svg()


@figure("c11-barriers")
def barriers() -> str:
    p = programs.load("barriers.py", upto=11)
    names = ("one chain, then the other", "alternating")
    f = Fig("c11-barriers", 680, 190, "The same dispatches in two orders, with the barriers the rule inserts")
    for row, name in enumerate(names):
        y = 40 + row * 76
        order, before = p.orders[name], p.barriers(p.orders[name])
        f.text(40, y - 14, f"{name}: {len(before)} barriers", "small", "start")
        for i, d in enumerate(order):
            f.box(40 + i * 80, y, 56, 30, d, "soft", "mono")
            if i in before:
                f.line(40 + i * 80 - 12, y - 8, 40 + i * 80 - 12, y + 38, "heavy")
    return f.svg()


@figure("c14-drift")
def drift() -> str:
    p = programs.load("drift.py", upto=14)
    n = 25
    f = Fig("c14-drift", 680, 360, "Timings of two identical kernels while the clock slows, in two orders")
    left, right = 70, 650
    for panel, (alternate, name) in enumerate(((False, "all A, then all B"), (True, "A, B, A, B"))):
        top, bottom = 30 + panel * 180, 30 + panel * 180 + 130
        a, b = p.timings(n, alternate)
        x = lambda k: left + (right - left) * k / (2 * n - 1)  # noqa: E731
        y = lambda t: bottom - (bottom - top) * (t - 1.9) / 0.8  # noqa: E731
        f.text(left, top - 12, name, "small", "start")
        for t in (2.0, 2.25, 2.5):
            f.line(left, y(t), right, y(t), "rule")
            f.text(left - 8, y(t) + 4, f"{t:.2f}", "small", "end")
        ks = np.arange(2 * n)
        first = ks % 2 == 0 if alternate else ks < n
        for k, t in zip(ks[first], a):
            dot(f, x(k), y(min(t, 2.7)), "hollow", 3.5)
        for k, t in zip(ks[~first], b):
            dot(f, x(k), y(min(t, 2.7)), "solid", 3.5)
        f.text(right, top - 12, "hollow A, solid B; time in ms, by run", "small", "end")
    return f.svg()
