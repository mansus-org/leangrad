"""The book's conceptual diagrams, laid out by hand with a few drawing helpers.

Run through make.py. Visual grammar (site/DESIGN.md): two inks. Computation
flows forward in solid ink; gradients flow backward pixel-dotted (class "grad");
the data a figure is about is solid or heavy, and the rest is hollow, thin or
dithered. Tones are only ever dither: a pattern of 2 px ink squares. Coordinates
are in pixels of the figure's own canvas (its viewBox); the page scales it to fit.
Each figure gets its own arrow-marker and pattern ids, because all figures
share one page.
"""

from __future__ import annotations

import math


TONES = {25: [(0, 0)], 50: [(0, 0), (2, 2)], 75: [(0, 0), (2, 0), (0, 2)]}


def tone_pattern(name: str, level: int) -> str:
    """A dither of 2 px ink squares, 25, 50 or 75 % dense, in a 4 x 4 tile."""
    squares = "".join(f'<rect x="{x}" y="{y}" width="2" height="2" class="solid"/>' for x, y in TONES[level])
    return f'<pattern id="{name}-tone-{level}" width="4" height="4" patternUnits="userSpaceOnUse">{squares}</pattern>'


def tone_level(a: float) -> int:
    """An opacity from 0 to 1 as 0 (none), 25, 50, 75 or 100 (solid)."""
    return 0 if a < 0.15 else 25 if a < 0.35 else 50 if a < 0.6 else 75 if a < 0.85 else 100


class Fig:
    def __init__(self, name: str, width: int, height: int, title: str) -> None:
        self.name, self.width, self.height, self.title = name, width, height, title
        self.parts: list[str] = []
        self.tones: set[int] = set()

    def add(self, s: str) -> None:
        self.parts.append(s)

    def tone(self, level: int) -> str:
        """The fill attribute value for a dither of this level; the pattern is defined with the figure."""
        self.tones.add(level)
        return f"url(#{self.name}-tone-{level})"

    def text(self, x, y, s, cls="", anchor="middle") -> None:
        c = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x:g}" y="{y:g}"{c} text-anchor="{anchor}">{s}</text>\n')

    def box(self, x, y, w, h, label="", cls="box", label_cls="") -> None:
        """A rectangle with a centred label; "\\n" in the label starts a new line."""
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>\n')
        lines = label.split("\n") if label else []
        for i, line in enumerate(lines):
            self.text(x + w / 2, y + h / 2 + 5 + (i - (len(lines) - 1) / 2) * 17, line, label_cls)

    def line(self, x1, y1, x2, y2, cls="thin") -> None:
        self.add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="{cls}"/>\n')

    def arrow(self, x1, y1, x2, y2, kind="ink") -> None:
        """A line ending in an arrowhead; kind is "ink", "grad" or "thin"."""
        self.add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="{kind}" '
                 f'marker-end="url(#{self.name}-{kind})"/>\n')

    def curve(self, d, kind="ink") -> None:
        """An SVG path (d) ending in an arrowhead."""
        self.add(f'<path d="{d}" class="{kind}" marker-end="url(#{self.name}-{kind})"/>\n')

    def svg(self) -> str:
        defs = "".join(
            f'<marker id="{self.name}-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="{fill}"/></marker>'
            for k, fill in (("ink", "solid"), ("grad", "solid-grad"), ("thin", "solid-muted")))
        defs += "".join(tone_pattern(self.name, level) for level in sorted(self.tones))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
                f'width="{self.width}" height="{self.height}" role="img" aria-label="{self.title}">\n'
                f"<title>{self.title}</title>\n<defs>{defs}</defs>\n{''.join(self.parts)}</svg>\n")


def neuron() -> str:
    f = Fig("neuron", 680, 250, "A perceptron: a weighted sum of the features plus b, then the sigmoid")
    cx, cy, r = 300, 121, 32
    for (label, y), w in zip([("x₁", 36), ("x₂", 86), ("x₃", 136), ("xₙ", 206)], ["w₁", "w₂", "w₃", "wₙ"]):
        f.add(f'<circle cx="60" cy="{y}" r="20" class="box"/>\n')
        f.text(60, y + 5, label)
        dx, dy = cx - 82, cy - y
        d = math.hypot(dx, dy)
        f.arrow(82, y, round(cx - dx / d * (r + 2), 1), round(cy - dy / d * (r + 2), 1))
        f.text(round(82 + dx * 0.45, 1), round(y + dy * 0.45 - 8, 1), w, "small")
    f.text(60, 177, "⋮")
    f.text(60, 244, "features", "small")
    f.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" class="box"/>\n')
    f.text(cx, cy + 5, "Σ + b")
    f.text(cx, cy + 56, "z = x · w + b", "small")
    f.arrow(cx + r + 2, cy, 398, cy)
    f.box(400, cy - 25, 80, 50, "σ")
    f.arrow(482, cy, 538, cy)
    f.box(540, cy - 25, 120, 50, "prediction")
    f.text(600, cy + 46, "between 0 and 1", "small")
    return f.svg()


def tape() -> str:
    f = Fig("tape", 700, 322, "The perceptron's tape: the forward nodes, and the backward nodes that grad appends")
    f.text(10, 14, "forward: recorded by the example", "small", "start")
    f.box(10, 24, 44, 26, "X", cls="soft", label_cls="mono")
    f.box(10, 62, 44, 26, "w", cls="soft", label_cls="mono")
    f.arrow(56, 37, 78, 50)
    f.arrow(56, 75, 78, 64)
    forward = [("matvec", 80, 70), ("add", 170, 62), ("σ", 252, 50), ("sub", 322, 56),
               ("mul", 412, 56), ("sum", 488, 56), ("scale", 564, 62)]
    for label, x, w in forward:
        f.box(x, 40, w, 34, label, label_cls="mono")
    for (_, xa, wa), (b, xb, _) in zip(forward, forward[1:]):
        if b == "mul":  # d · d: the same value feeds both inputs
            f.arrow(xa + wa + 2, 51, xb - 2, 51)
            f.arrow(xa + wa + 2, 63, xb - 2, 63)
        else:
            f.arrow(xa + wa + 2, 57, xb - 2, 57)
    f.arrow(628, 57, 650, 57)
    f.text(664, 62, "L", "mono")
    f.box(110, 112, 40, 28, "b", cls="soft", label_cls="mono")
    f.arrow(152, 126, 168, 126)
    f.box(170, 110, 62, 32, "expand", label_cls="mono")
    f.arrow(201, 108, 201, 76)
    f.box(329, 112, 42, 28, "y", cls="soft", label_cls="mono")
    f.arrow(350, 110, 350, 76)

    f.line(10, 166, 690, 166, "rule")
    f.text(10, 182, "backward: appended by grad, runs from right to left", "small grad", "start")
    f.box(632, 204, 40, 32, "1", label_cls="mono")
    f.text(652, 256, "∂L/∂L", "small grad")
    f.box(552, 204, 60, 32, "scale", label_cls="mono")
    f.box(466, 204, 66, 32, "expand", label_cls="mono")
    f.box(388, 190, 58, 28, "mul", label_cls="mono")
    f.box(388, 236, 58, 28, "mul", label_cls="mono")
    f.box(314, 204, 54, 32, "add", label_cls="mono")
    f.box(222, 204, 72, 32, "σ back", label_cls="mono")
    f.box(150, 190, 52, 28, "sum", label_cls="mono")
    f.box(132, 236, 74, 28, "mattvec", label_cls="mono")
    f.text(144, 209, "∂L/∂b =", "mono grad", "end")
    f.text(126, 255, "∂L/∂w =", "mono grad", "end")
    for a in [(630, 220, 614, 220), (550, 220, 534, 220), (464, 214, 448, 206), (464, 226, 448, 248),
              (386, 206, 370, 214), (386, 248, 370, 226), (312, 220, 296, 220),
              (220, 214, 204, 206), (220, 226, 208, 246)]:
        f.arrow(*a, kind="grad")
    f.text(417, 286, "d was used twice: add both parts", "small grad")
    f.text(10, 312, "X and y need no gradient, so none is built for them (pruning)", "small", "start")
    return f.svg()


def floats() -> str:
    f = Fig("floats", 700, 236, "Bit layouts of float32, bfloat16 and float64, drawn to scale")
    x = 100

    def part(x, y, w, h, kind):
        if kind == "exponent":  # a 50 % dither with a thin outline
            f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f.tone(50)}"/>\n')
            f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" class="thin"/>\n')
        else:
            f.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" class="{"solid" if kind == "sign" else "outline"}"/>\n')

    for kind, label in (("sign", "sign"), ("exponent", "exponent: the range"), ("mantissa", "mantissa: the digits")):
        part(x, 10, 14, 14, kind)
        f.text(x + 20, 22, label, "small", "start")
        x += 20 + len(label) * 7 + 24
    rows = [("float32", 8, 23, "1 + 8 + 23 bits: about 7 decimal digits, numbers up to about 3·10³⁸"),
            ("bf16", 8, 7, "1 + 8 + 7 bits: 2 to 3 digits, but float32's range"),
            ("float64", 11, 52, "1 + 11 + 52 bits: about 16 digits, numbers up to about 10³⁰⁸")]
    for i, (name, e, m, note) in enumerate(rows):
        y = 46 + i * 64
        f.text(10, y + 19, name, "mono", "start")
        x = 100
        for bits, kind in ((1, "sign"), (e, "exponent"), (m, "mantissa")):
            part(x, y, bits * 6, 26, kind)
            x += bits * 6 + 2
        f.text(100, y + 46, note, "small", "start")
    return f.svg()


def gpu() -> str:
    f = Fig("gpu", 700, 284, "How GPU threads are grouped, and the memory levels from fastest to largest")
    f.box(10, 10, 384, 264, cls="soft")
    f.text(202, 34, "the GPU: 40 compute units (CUs)")
    for i, x in enumerate((26, 106, 186)):
        f.box(x, 48, 70, 38, f"CU {i}")
    f.text(281, 72, "…")
    f.box(306, 48, 72, 38, "CU 39")
    f.box(26, 102, 352, 158)
    f.text(202, 124, "one workgroup of 256 threads, on one CU", "small")
    for i in range(4):
        f.box(38 + i * 84, 136, 76, 58, "subgroup\n64 lanes", cls="soft")
    f.text(202, 220, "a subgroup's lanes run in lockstep", "small")
    f.text(202, 242, "the workgroup shares 64 KB of shared memory", "small")
    f.text(560, 22, "memory, fastest and smallest first", "small")
    levels = [("registers", "per thread"), ("shared memory", "per workgroup, 64 KB"),
              ("caches", "automatic"), ("DRAM", "the system's memory")]
    for i, (name, note) in enumerate(levels):
        w = 140 + i * 40
        f.box(560 - w / 2, 34 + i * 60, w, 50, f"{name}\n{note}")
    return f.svg()


def vulkan() -> str:
    f = Fig("vulkan", 700, 292, "Set up once, record once, replay every training step")
    f.text(10, 16, "set up once", "small", "start")
    chain = [("instance", 10), ("physical\ndevice", 120), ("device", 230), ("queue", 340)]
    for label, x in chain:
        f.box(x, 26, 90, 48, label)
    for (_, a), (_, b) in zip(chain, chain[1:]):
        f.arrow(a + 92, 50, b - 2, 50)
    f.box(470, 26, 100, 48, "buffers")
    f.box(590, 26, 100, 48, "pipelines\n(SPIR-V)")
    f.text(10, 106, "record once: the command buffer", "small", "start")
    x = 10
    for item in ["dispatch", "dispatch", "barrier", "dispatch", "barrier", "dispatch", "…"]:
        w = {"dispatch": 86, "barrier": 66}.get(item, 40)
        f.box(x, 116, w, 36, item, cls="box" if item == "dispatch" else "soft",
              label_cls="small" if item == "barrier" else "")
        x += w + 8
    f.text(10, 186, "every training step", "small", "start")
    steps = [("write inputs", 10, 130), ("submit", 190, 110), ("wait on the fence", 350, 140), ("read results", 540, 140)]
    for label, x, w in steps:
        f.box(x, 196, w, 44, label)
    for (_, a, wa), (_, b, _) in zip(steps, steps[1:]):
        f.arrow(a + wa + 2, 218, b - 2, 218)
    f.curve("M 610 242 C 610 272, 75 272, 75 244", "thin")
    f.text(342, 286, "replay for the next step", "small")
    return f.svg()


def reduce_tree() -> str:
    f = Fig("reduce", 700, 244, "Tree reduction: 8 values summed in 3 rounds")
    rounds = [[3, 1, 4, 1, 5, 9, 2, 6]]
    while len(rounds[-1]) > 1:
        prev, half = rounds[-1], len(rounds[-1]) // 2
        rounds.append([prev[i] + prev[i + half] for i in range(half)])
    notes = ["8 threads, one value each", "round 1: thread t adds value t + 4",
             "round 2: thread t adds value t + 2", "round 3: thread 0 holds the sum"]
    for r, row in enumerate(rounds):
        y = 14 + r * 60
        for i, v in enumerate(row):
            f.box(20 + i * 52, y, 40, 30, str(v), label_cls="mono")
            if r:
                half = len(rounds[r - 1]) // 2
                for src in (i, i + half):
                    f.line(20 + src * 52 + 20, y - 30, 20 + i * 52 + 20, y)
        f.text(450, y + 20, notes[r], "small", "start")
    return f.svg()


def fusion() -> str:
    f = Fig("fusion", 700, 286, "Unfused, the step reads X twice; fused, it reads each row once")
    f.text(10, 18, "one kernel per node: X is read twice", "small", "start")
    f.box(10, 30, 110, 60, "X in memory\n512 MiB", cls="soft")
    f.box(160, 42, 90, 36, "matvec", label_cls="mono")
    f.box(290, 42, 150, 36, "row-wise nodes")
    f.box(480, 42, 100, 36, "mattvec", label_cls="mono")
    f.arrow(122, 60, 158, 60)
    f.arrow(252, 60, 288, 60)
    f.arrow(442, 60, 478, 60)
    f.curve("M 65 92 C 65 128, 530 128, 530 82")
    f.text(300, 142, "the second read of X: 512 MiB more", "small")
    f.text(10, 172, "fused (rowfused.comp): X is read once", "small", "start")
    f.box(10, 186, 110, 60, "X in memory\n512 MiB", cls="soft")
    f.box(160, 186, 530, 90)
    f.text(425, 206, "for each row r, in one subgroup's registers:", "small")
    steps = ["z = X[r] · w", "row program", "Xᵀg += g·X[r]"]
    for i, s in enumerate(steps):
        f.box(176 + i * 172, 218, 150, 40, s, cls="soft", label_cls="mono")
        if i:
            f.arrow(176 + i * 172 - 20, 238, 176 + i * 172 - 2, 238)
    f.arrow(122, 216, 174, 236)
    f.text(65, 266, "each row read once", "small")
    return f.svg()


def tiling() -> str:
    f = Fig("tiling", 700, 306, "Tiled matrix product: one workgroup computes one 64 × 64 tile of C")
    f.box(190, 20, 160, 120, cls="soft")  # B: k rows, n columns
    for y, h, level in ((20, 40, 25), (60, 22, 75), (82, 58, 25)):  # the column, and its 16-row slice
        f.add(f'<rect x="240" y="{y}" width="40" height="{h}" fill="{f.tone(level)}"/>\n')
    f.text(270, 13, "B (k × n)", "small")
    f.box(20, 160, 120, 120, cls="soft")  # A: m rows, k columns
    for x, w, level in ((20, 40, 25), (60, 22, 75), (82, 58, 25)):  # the row, and its 16-column slice
        f.add(f'<rect x="{x}" y="180" width="{w}" height="40" fill="{f.tone(level)}"/>\n')
    f.text(80, 298, "A (m × k)", "small")
    f.box(190, 160, 160, 120, cls="soft")  # C: m rows, n columns
    f.add('<rect x="240" y="180" width="40" height="40" class="solid"/>\n')
    f.text(270, 298, "C (m × n)", "small")
    f.arrow(142, 200, 236, 200)
    f.arrow(260, 142, 260, 176)
    f.box(400, 40, 290, 96)
    f.text(545, 64, "each step, into shared memory:", "small")
    f.text(545, 90, "a 64 × 16 slice of A and", "mono")
    f.text(545, 110, "a 16 × 64 slice of B", "mono")
    f.box(400, 166, 290, 96)
    f.text(545, 190, "then each of the 256 threads:", "small")
    f.text(545, 216, "updates a 4 × 4 block", "mono")
    f.text(545, 236, "of the tile, in registers", "mono")
    return f.svg()


def lm() -> str:
    f = Fig("lm", 700, 216, "From text to a loss: token ids, embedding rows, the model, logits, probabilities, cross-entropy")
    for i, ch in enumerate("the"):
        f.box(10 + i * 40, 30, 34, 38, ch, label_cls="mono")
    f.text(60, 88, "characters", "small")
    f.arrow(132, 49, 162, 49)
    f.box(164, 24, 104, 50, "embedding\nlookup")
    f.arrow(270, 49, 300, 49)
    f.box(302, 24, 112, 50, "transformer\nblocks")
    f.arrow(416, 49, 446, 49)
    logits = [1.8, 3.0, 5.0, 2.2, 1.2, 4.0, 2.6]
    exps = [math.exp(z) for z in logits]
    probs = [e / sum(exps) for e in exps]  # the real softmax of the bars above
    for i, z in enumerate(logits):
        f.add(f'<rect x="{450 + i * 18}" y="{74 - z * 10:g}" width="13" height="{z * 10:g}" class="hollow"/>\n')
    f.text(512, 92, "logits: one per entry", "small")
    f.arrow(512, 100, 512, 124)
    for i, p in enumerate(probs):
        cls = "solid" if i == 2 else "hollow"
        f.add(f'<rect x="{450 + i * 18}" y="{190 - p * 70:.1f}" width="13" height="{p * 70:.1f}" class="{cls}"/>\n')
    f.text(512, 208, "softmax: probabilities", "small")
    f.text(250, 160, "loss = −log p(right next token)", "mono")
    f.text(250, 184, "small when the solid bar is tall", "small")
    return f.svg()


def block() -> str:
    f = Fig("block", 680, 330, "One transformer block: two sub-layers, each added back into the residual stream")
    f.line(120, 24, 120, 316, "ink")
    f.text(120, 16, "residual stream x", "small")
    for sub, note, y in (("attention\n(causal, RoPE)", "tokens look at\nearlier tokens", 50),
                         ("SwiGLU\nfeed-forward", "each token\non its own", 190)):
        f.arrow(120, y + 20, 218, y + 20)
        f.box(220, y, 110, 40, "RMSNorm")
        f.arrow(332, y + 20, 378, y + 20)
        f.box(380, y - 8, 150, 56, sub)
        f.curve(f"M 455 {y + 50} C 455 {y + 95}, 160 {y + 95}, 135 {y + 86}")
        f.add(f'<circle cx="120" cy="{y + 84}" r="13" class="box"/>\n')
        f.text(120, y + 90, "+")
        for i, line in enumerate(note.split("\n")):
            f.text(548, y + 14 + i * 18, line, "small", "start")
    return f.svg()


def kvcache() -> str:
    f = Fig("kvcache", 700, 262, "One decoding step with a KV cache")
    rows = 6
    f.box(10, 106, 90, 44, "q\n(token t)")
    for name, x0 in (("K cache", 150), ("V cache", 400)):
        f.text(x0 + 75, 30, name, "small")
        for i in range(rows):
            y = 40 + i * 30
            new = i == rows - 1
            f.add(f'<rect x="{x0}" y="{y}" width="150" height="24" class="{"solid" if new else "soft"}"/>\n')
    f.text(140, 57, "0", "small", "end")
    f.text(140, 207, "t", "small", "end")
    for i in range(rows):  # q is compared with every key
        f.line(102, 128, 148, 52 + i * 30)
    f.arrow(304, 130, 396, 130)
    f.text(350, 92, "softmax:", "small")
    f.text(350, 108, "one weight", "small")
    f.text(350, 124, "per row", "small")
    for i in range(rows):  # the output is the weighted sum of the values
        f.line(552, 52 + i * 30, 598, 128)
    f.box(600, 106, 90, 44, "output")
    f.text(350, 246, "row t is new this step; rows 0 to t − 1 were stored by earlier steps", "small")
    return f.svg()


def grpo() -> str:
    f = Fig("grpo", 700, 276, "One GRPO step: sample a group, score it, weigh each sample by its advantage, update")
    f.box(10, 92, 90, 44, "prompt")
    f.arrow(102, 114, 138, 114)
    for i, (label, r) in enumerate((("sample 1", "r₁"), ("sample 2", "r₂"), ("⋮", "⋮"), ("sample G", "r<tspan baseline-shift=\"sub\" font-size=\"11\">G</tspan>"))):
        y = 20 + i * 52
        if label == "⋮":
            f.text(205, y + 26, "⋮")
            f.text(375, y + 26, "⋮")
            continue
        f.box(140, y, 130, 40, label, cls="soft")
        f.arrow(272, y + 20, 338, y + 20)
        f.box(340, y, 70, 40, r, label_cls="mono")
    f.text(305, 14, "reward", "small")
    f.arrow(412, 114, 448, 114)
    f.box(450, 70, 140, 88, "advantage:\n(r − mean)\n÷ std")
    f.arrow(592, 114, 618, 114, "grad")
    f.box(620, 64, 70, 100, "update\nthe\nmodel")
    f.curve("M 655 166 C 655 264, 55 264, 55 138", "thin")
    f.text(355, 268, "the next step samples from the updated model", "small")
    return f.svg()


def distill() -> str:
    f = Fig("distill", 700, 262, "Distillation: the teacher's top-32 log-probabilities, saved once, train the student")
    f.text(10, 16, "once, ahead of time (llm/teacher.py)", "small", "start")
    f.box(10, 28, 120, 50, "training text\n4,000 chats", cls="soft")
    f.arrow(132, 53, 168, 53)
    f.box(170, 22, 160, 62, "teacher\nQwen3.6-35B-A3B\n4-bit, llama.cpp")
    f.arrow(332, 53, 368, 53)
    f.box(370, 28, 150, 50, "top-32 log-probs\n+ tail, on disk", cls="soft")
    f.text(10, 134, "every training step (llm/distill.py)", "small", "start")
    f.box(10, 146, 120, 50, "the same text", cls="soft")
    f.arrow(132, 171, 168, 171)
    f.box(170, 140, 160, 62, "student\nQwen3.5-0.8B\nPyTorch, bf16")
    f.arrow(332, 171, 368, 171)
    f.box(370, 146, 150, 50, "student's\nlog-probs")
    f.box(560, 94, 130, 54, "loss:\nKL(teacher ‖ student)", label_cls="small")
    f.arrow(522, 60, 572, 92)
    f.arrow(522, 164, 572, 150)
    f.curve("M 625 150 C 625 246, 250 246, 250 206", "grad")
    f.text(440, 256, "the gradient updates the student", "small grad")
    return f.svg()


def decide() -> str:
    f = Fig("decide", 700, 210, "A decision: one forward pass, then a softmax over the option letters only")
    f.box(10, 22, 190, 150, cls="soft")
    for i, s in enumerate(("I got a new phone and", "my card won't work.", "", "Question: ...?", "A. card not working",
                           "B. lost phone", "C. exchange rate")):
        f.text(22, 46 + i * 19, s, "small", "start")
    f.arrow(202, 97, 238, 97)
    f.box(240, 62, 120, 70, "the model,\nonce")
    f.arrow(362, 97, 398, 97)
    f.text(465, 14, "scores of the next token", "small")
    for i, (s, z) in enumerate((("A", "21.3"), ("B", "19.9"), ("C", "15.2"), ("the other 151,933", "not computed"))):
        f.box(400, 22 + i * 38, 130, 34, f"{s}  {z}" if i < 3 else "", cls="box" if i < 3 else "soft", label_cls="mono")
    f.text(465, 150, "the other 151,933:", "small")
    f.text(465, 166, "not computed", "small")
    f.arrow(532, 77, 578, 77)
    f.text(555, 66, "softmax", "small")
    for i, s in enumerate(("0.80", "0.20", "0.00")):
        f.box(580, 22 + i * 38, 100, 34, s, label_cls="mono")
    f.text(350, 202, "nothing is written: the probabilities are the answer", "small")
    return f.svg()


def latent() -> str:
    f = Fig("latent", 700, 300, "Multi-head latent attention: one small latent per token is cached, and every head's keys and values come from it")
    f.text(10, 16, "one token's cache, drawn to scale (DeepSeek-V3, one layer)", "small", "start")
    f.box(10, 26, 680, 22, cls="outline")
    f.text(350, 42, "128 heads with a key and a value each: 32,768 numbers", "small")
    f.box(10, 56, 12, 22, cls="solid")
    f.text(30, 72, "latent + rotary key: 576 numbers", "small link", "start")
    f.line(10, 98, 690, 98, "rule")
    f.box(10, 180, 90, 40, "token h")
    f.arrow(102, 192, 158, 160)
    f.text(124, 166, "W↓", "small")
    f.arrow(102, 208, 158, 250)
    f.box(160, 136, 100, 44, "latent c\n512", cls="heavy", label_cls="link")
    f.box(160, 232, 100, 44, "rotary key\n64", cls="heavy", label_cls="link")
    f.text(210, 206, "cached", "small link")
    f.arrow(262, 150, 338, 130)
    f.text(290, 124, "W↑ key", "small")
    f.arrow(262, 166, 338, 190)
    f.text(292, 204, "W↑ value", "small")
    f.box(340, 112, 110, 36, "128 keys")
    f.box(340, 174, 110, 36, "128 values")
    f.arrow(452, 130, 508, 142)
    f.arrow(452, 192, 508, 178)
    f.arrow(262, 254, 536, 198)
    f.box(510, 128, 100, 66, "attention\nper head")
    f.arrow(612, 161, 642, 161)
    f.text(670, 166, "W out")
    f.text(395, 166, "never stored", "small")
    return f.svg()


def attention_patterns() -> str:
    """Who may look at whom, for 24 tokens. The chosen columns are the best of a fixed random score."""
    import random
    rng = random.Random(3)
    n, cell, top = 24, 6.6, 34
    f = Fig("attention-patterns", 700, 246, "Four attention patterns over 24 tokens: all earlier tokens, a window with the first tokens, a chosen few, and compressed blocks")
    worth = [rng.random() for _ in range(n)]

    def cells(x0, t, columns, fill, width=1):
        for c in columns:
            f.add(f'<rect x="{x0 + c * cell:.1f}" y="{top + t * cell:.1f}" width="{width * cell - 1:.1f}" '
                  f'height="{cell - 1:.1f}" {fill}/>\n')

    titles = [("full", "300 entries read"), ("window + first tokens", ""), ("+ a chosen few", ""), ("+ compressed blocks", "")]
    for k, (title, _) in enumerate(titles):
        x0, total = 10 + k * 175, 0
        f.text(x0 + n * cell / 2, 20, title, "small")
        for t in range(n):
            recent = set(range(max(0, t - 3), t + 1))
            if k == 0:
                seen, blocks = set(range(t + 1)), []
            elif k == 1:
                seen, blocks = recent | set(range(min(2, t + 1))), []
            elif k == 2:
                base = recent | set(range(min(2, t + 1)))
                rest = sorted((c for c in range(t + 1) if c not in base), key=lambda c: -worth[c] - 0.5 * math.sin(c * t))
                seen, blocks = base, rest[:3]
                cells(x0, t, blocks, 'class="solid"')
            else:
                seen, blocks = recent, [4 * b for b in range((t + 1) // 4)]
                cells(x0, t, blocks, 'class="solid"', 4)
            cells(x0, t, seen, f'fill="{f.tone(50)}"')
            total += len(seen) + len(blocks)
        f.text(x0 + n * cell / 2, top + n * cell + 18, f"{total} entries read", "small")
    f.text(10, 236, "Row: a token's query. Column: a token it can read. Shaded: read as it is. Solid: chosen, or 4 tokens stored as one.",
           "small", "start")
    return f.svg()


def compress() -> str:
    f = Fig("compress", 700, 236, "Compressed attention: blocks of four tokens become one entry each, and the newest tokens stay whole")
    x = lambda i: 10 + i * 48
    f.text(10, 16, "14 tokens so far", "small", "start")
    for i in range(14):
        f.box(x(i), 26, 40, 30, f"{i}", cls="box", label_cls="mono")
    for b in range(3):
        left, right = x(4 * b), x(4 * b + 3) + 40
        mid = (left + right) / 2
        f.line(left, 66, right, 66, "ink")
        f.arrow(mid, 66, mid, 116)
        if b:
            f.arrow(x(4 * b - 2) - 4, 68, mid - 14, 116, "thin")
        f.box(mid - 44, 118, 88, 34, f"entry {b}", cls="soft", label_cls="link")
    f.text(x(12) + 44, 84, "unfinished:", "small")
    f.text(x(12) + 44, 101, "no entry yet", "small")
    f.line(x(10), 176, x(13) + 40, 176, "ink")
    f.text(x(12) - 4, 196, "window: read whole", "small")
    f.text(10, 180, "thin: each entry also mixes in the block before", "small", "start")
    f.text(10, 226, "token 13's query reads entries 0, 1 and 2, and tokens 10 to 13", "small", "start")
    return f.svg()


def streams() -> str:
    f = Fig("streams", 700, 250, "Hyper-connections: four residual streams, mixed by B, read through A and written through C")
    ys = [40, 80, 120, 160]
    for y in ys:
        f.arrow(40, y, 248, y)
        f.arrow(322, y, 588, y)
        f.arrow(614, y, 680, y)
        f.add(f'<circle cx="600" cy="{y}" r="11" class="box"/>\n')
        f.text(600, y + 5, "+")
    f.text(22, 105, "X")
    f.box(250, 24, 70, 152, "B\n4 × 4\nmixes", cls="soft", label_cls="link")
    for i, y in enumerate(ys):
        f.arrow(70 + i * 14, y, 70 + i * 14, 206, "thin")
    f.box(60, 208, 66, 32, "A: read")
    f.arrow(128, 224, 288, 224)
    f.box(290, 208, 130, 32, "attention or FFN")
    f.arrow(422, 224, 498, 224)
    f.box(500, 208, 76, 32, "C: write")
    for i, y in enumerate(ys):
        f.curve(f"M{524 + i * 12},208 L{524 + i * 12},{y + 18} L590,{y + 6}", "thin")
    f.text(180, 16, "four copies of the residual stream", "small")
    return f.svg()


def speculate() -> str:
    """The acceptance rule on two made-up distributions; the numbers under it are computed from them."""
    p, q = [0.40, 0.25, 0.20, 0.10, 0.05], [0.25, 0.45, 0.10, 0.15, 0.05]
    f = Fig("speculate", 700, 280, "Speculative sampling: the overlap of the two models' distributions is the chance a guess is accepted")
    base, scale = 214, 380
    f.line(10, base, 420, base, "rule")
    for i, (a, b) in enumerate(zip(p, q)):
        x = 24 + i * 80
        f.add(f'<rect x="{x}" y="{base - min(a, b) * scale:.1f}" width="56" height="{min(a, b) * scale:.1f}" fill="{f.tone(50)}"/>\n')
        f.line(x, base - a * scale, x + 56, base - a * scale, "ink")
        f.add(f'<line x1="{x}" y1="{base - b * scale:.1f}" x2="{x + 56}" y2="{base - b * scale:.1f}" class="ink" stroke-dasharray="5 4"/>\n')
        f.text(x + 28, base + 18, f"token {i}", "small")
    f.text(440, 60, "big model p", "small", "start")
    f.line(540, 56, 580, 56, "ink")
    f.text(440, 84, "small model q", "small", "start")
    f.add('<line x1="540" y1="80" x2="580" y2="80" class="ink" stroke-dasharray="5 4"/>\n')
    f.text(440, 120, "shaded: min(p, q), the guesses kept", "small link", "start")
    f.text(440, 148, f"it adds up to {sum(map(min, p, q)):.2f}: that is", "small", "start")
    f.text(440, 166, "the chance to accept", "small", "start")
    f.text(440, 194, "above the shade, p &gt; q: what a", "small", "start")
    f.text(440, 212, "rejected guess is redrawn from", "small", "start")
    f.text(10, 262, "Token 1 is guessed too often, so it is kept with probability 0.25 / 0.45 = 0.56.", "small", "start")
    return f.svg()


def packing() -> str:
    f = Fig("packing", 680, 268, "Four rows of chats, padded and packed")
    scale, h, gap = 0.62, 26, 8  # pixels per token, height of a row, space between rows
    chats = [(1, 900), (2, 180), (3, 420), (4, 310)]

    def row(y, items, window):
        f.add(f'<rect x="10" y="{y}" width="{window * scale:g}" height="{h}" class="thin" fill="none"/>\n')
        x = 10
        for name, n in items:
            f.add(f'<rect x="{x:g}" y="{y}" width="{n * scale:g}" height="{h}" class="box"/>\n')
            f.text(x + n * scale / 2, y + 18, f"{name}", "small")
            x += n * scale

    f.text(10, 16, "Padded to the longest: 3,600 tokens processed for 1,810 real ones", "small", "start")
    for i, chat in enumerate(chats):
        row(26 + i * (h + gap), [chat], 900)
    f.text(480, 26 + (h + gap) + 18, "padding", "small")
    f.text(10, 182, "Packed: 2,048 tokens processed for the same 1,810", "small", "start")
    row(192, [chats[0]], 1024)
    row(192 + h + gap, chats[1:], 1024)
    return f.svg()


def lora() -> str:
    f = Fig("lora", 680, 262, "A frozen weight matrix with two thin trained matrices beside it")
    f.text(24, 128, "x", "mono")
    f.arrow(36, 116, 96, 72)
    f.arrow(36, 132, 96, 196)
    f.box(100, 14, 200, 116, "W, frozen\n896 × 896", "box")
    f.box(100, 184, 200, 24, "A: 16 × 896", "outline")
    f.arrow(300, 196, 346, 196)
    f.text(324, 186, "16", "small")
    f.box(350, 138, 24, 116, "", "outline")
    f.text(386, 236, "B: 896 × 16, starts at 0", "small", "start")
    f.arrow(300, 72, 470, 108)
    f.arrow(374, 180, 470, 128)
    f.text(436, 168, "× α/r", "small", "start")
    f.add('<circle cx="484" cy="118" r="13" class="box"/>\n')
    f.text(484, 123, "+")
    f.arrow(497, 118, 540, 118)
    f.text(554, 123, "y", "mono")
    f.text(386, 40, "802,816 numbers, not trained", "small", "start")
    f.text(100, 230, "A and B: 28,672 trained", "small", "start")
    return f.svg()


def repo_map() -> str:
    steps = [("Examples/Perceptron.lean", "builds the tape; grad appends the backward pass"),
             ("LeanGrad/Tape.lean", "the builders: one function per op"),
             ("LeanGrad/Autodiff.lean", "grad: one VJP rule per op"),
             ("LeanGrad/Gpu/Plan.lean", "buffers, dispatches, levels, fusion"),
             ("LeanGrad/Gpu/Backend.lean", "compiles the plan once, replays it"),
             ("gpu/lean_vk.c", "from Lean values to C"),
             ("gpu/tape_vk.c", "the Vulkan runtime"),
             ("gpu/kernels/*.comp", "the kernels, compiled to SPIR-V")]
    f = Fig("map", 680, 20 + len(steps) * 46 + 20, "One training step of the perceptron, through the files that handle it")
    for i, (path, note) in enumerate(steps):
        y = 14 + i * 46
        f.box(10, y, 250, 32, path, label_cls="mono")
        f.text(276, y + 21, note, "small", "start")
        if i:
            f.arrow(135, y - 13, 135, y - 1)
    f.text(10, 20 + len(steps) * 46 + 12, "python/src/leangrad/ follows the same steps, file for file", "small", "start")
    return f.svg()


DIAGRAMS = {"neuron": neuron, "tape": tape, "floats": floats, "gpu": gpu, "vulkan": vulkan,
            "reduce": reduce_tree, "fusion": fusion, "tiling": tiling, "lm": lm, "block": block,
            "kvcache": kvcache, "latent": latent, "attention-patterns": attention_patterns, "compress": compress,
            "streams": streams, "speculate": speculate, "grpo": grpo, "distill": distill, "decide": decide,
            "packing": packing, "lora": lora, "map": repo_map}
