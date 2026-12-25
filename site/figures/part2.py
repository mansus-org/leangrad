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


