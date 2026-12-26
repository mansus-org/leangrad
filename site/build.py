"""Build the LeanGrad website: the book, and every source file.

    cd python && uv run --group site ../site/build.py

Writes site/public/, which the Dockerfile serves as it is:

  index.html          one page with a view per part: the contents, 35 chapters,
                      the glossary, the code index, and how the book was
                      checked. CSS shows the view whose id is in the address
                      (#ch-3, #glossary, #code)
  code/<path>.html    every source file of the repository, highlighted, with
                      line numbers, and links back to the chapters that explain
                      it
  leangrad.pdf, .epub the book to read offline (site/ebook.py)
  style.css, app.js   the look (site/DESIGN.md) and the little script there is
  favicon.svg         the sign, for the browser's tab

The text comes from docs/ (README.md for the introduction and the parts,
NN-*.md for the chapters, answers.md, glossary.md, verification.md) and the code from the
repository itself, so the site matches both: rebuild after changing either.
Inside the text, a file name in `backticks` links to its code page, "chapter 3"
links to its view, and a figure marker
    <!-- figure: tape | The perceptron's tape, forward and backward -->
becomes the drawing site/figures/tape.svg with a numbered caption (on
GitHub the markers are invisible comments).
"""

from __future__ import annotations

import html
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

import ebook

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
DOCS = REPO / "docs"
OUT = SITE / "public"
REPO_URL = "https://github.com/mansus-org/leangrad"
FONTS = ("https://fonts.googleapis.com/css2?family=Anybody:wdth,wght@50..150,300..900"
         "&family=Atkinson+Hyperlegible+Next:ital,wght@0,200..800;1,200..800"
         "&family=Atkinson+Hyperlegible+Mono:ital,wght@0,200..800;1,200..800&display=swap")
FIGURE = re.compile(r"^<!-- figure: (\S+) \| (.+?) -->$", re.MULTILINE)


def highlight_block(code: str, language: str, _attrs: str) -> str:
    """Colour a ``` block that names its language; "" leaves it plain."""
    lexer, label = {"python": ("python", "Python"), "pycon": ("pycon", "Python session"), "lean": ("lean4", "Lean"),
                    "glsl": ("glsl", "GLSL"), "nix": ("nix", "Nix"), "c": ("c", "C")}.get(language, (None, ""))
    if lexer is None:
        return ""
    spans = highlight(code, get_lexer_by_name(lexer, stripnl=False), HtmlFormatter(nowrap=True))
    return f'<pre class="hl" data-lang="{label}"><code>{spans}</code></pre>\n'


md = MarkdownIt("commonmark", {"highlight": highlight_block}).enable("table")


# ---------------------------------------------------------------- the code

# Which files the site shows, and how to highlight them. Generated files
# (models, logs, the built site, the lock file), the reader's own programs
# (python/mine/) and docs/ (which becomes the book) are left out.
SKIP_DIRS = {".git", ".lake", ".venv", "venv", "site-packages", "__pycache__", ".pytest_cache", ".direnv", "work",
             "public", "mine"}
LANGUAGE = {".lean": "lean4", ".py": "python", ".c": "c", ".h": "c", ".cpp": "cpp", ".comp": "glsl",
            ".glsl": "glsl", ".nix": "nix", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
            ".patch": "diff", ".css": "css", ".js": "js", ".json": "json", ".sh": "bash"}
NAMED = {"Dockerfile": "docker", ".dockerignore": "text", ".gitignore": "text", "lean-toolchain": "text"}

# The order of the code index: the engine first, as the book reads it.
DIRECTORY_ORDER = ["", "LeanGrad", "LeanGrad/Gpu", "Examples", "gpu", "gpu/kernels", "python",
                   "python/src/leangrad", "python/src/leangrad/gpu", "python/tests", "python/examples",
                   "python/bench", "python/llm", "site", "site/figures", "nix", ".k3s", ".github/workflows"]


def sources() -> list[str]:
    """Repository-relative paths of the files the site shows."""
    found = []
    for p in sorted(REPO.rglob("*")):
        rel = p.relative_to(REPO)
        if not p.is_file() or any(part in SKIP_DIRS for part in rel.parts):
            continue
        r = rel.as_posix()
        if r.startswith("docs/") or r == "python/uv.lock" or (r.startswith("site/figures/") and r.endswith(".svg")):
            continue
        if p.suffix in LANGUAGE or p.name in NAMED or p.suffix == ".md":
            found.append(r)
    return found


# The engine exists twice. The page of each file links to the same file in the
# other language, so a reader can move between them.
TWINS = {
    "LeanGrad/Tape.lean": "python/src/leangrad/tape.py",
    "LeanGrad/Autodiff.lean": "python/src/leangrad/autodiff.py",
    "LeanGrad/Cpu.lean": "python/src/leangrad/cpu.py",
    "LeanGrad/GradCheck.lean": "python/src/leangrad/gradcheck.py",
    "LeanGrad/Gpu/Fusion.lean": "python/src/leangrad/gpu/fusion.py",
    "LeanGrad/Gpu/Plan.lean": "python/src/leangrad/gpu/plan.py",
    "LeanGrad/Gpu/Backend.lean": "python/src/leangrad/gpu/backend.py",
    "LeanGrad/Gpu/Vulkan.lean": "python/src/leangrad/gpu/vulkan.py",
    "LeanGrad/Gpu/Kompute.lean": "python/src/leangrad/gpu/kompute.py",
    "LeanGrad/Transformer.lean": "python/src/leangrad/transformer.py",
    "Examples/Perceptron.lean": "python/examples/perceptron.py",
    "Examples/Check.lean": "python/tests/test_engine.py",
}
OTHER_LANGUAGE = {**{lean: ("Python", python) for lean, python in TWINS.items()},
                  **{python: ("Lean", lean) for lean, python in TWINS.items()}}


def page_path(path: str) -> str:
    """Where a source file's page lives, relative to the site root. A leading
    dot becomes "_", because some servers hide dot-directories."""
    return "code/" + "/".join(("_" + part[1:]) if part.startswith(".") else part
                              for part in path.split("/")) + ".html"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "root"


def normalize(path: str) -> str:
    """Resolve "." and ".." in a relative path."""
    parts: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


@dataclass
class Site:
    files: list[str]
    dirs: set[str] = field(default_factory=set)
    by_name: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # file or directory -> the views that mention it, as {id: label}
    mentions: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))

    def __post_init__(self) -> None:
        for f in self.files:
            self.by_name[f.rsplit("/", 1)[-1]].append(f)
            parts = f.split("/")
            for i in range(1, len(parts)):
                self.dirs.add("/".join(parts[:i]))

    def find(self, text: str, base: str = "") -> str | None:
        """The file or directory a piece of text names, or None. Tries the text
        as a path from `base`, from the root, from python/src and python/,
        under gpu/kernels, and as a unique file name."""
        t = text.strip().removeprefix("./")
        if not t or " " in t or t.startswith("-"):
            return None
        if "*" in t:  # gpu/kernels/*.comp: the directory
            t = t.split("*", 1)[0]
        t = t.rstrip("/")
        candidates = ([f"{base}/{t}"] if base else []) + [t, f"python/src/{t}", f"python/{t}", f"gpu/kernels/{t}"]
        for c in map(normalize, candidates):
            if c and (c in self.files or c in self.dirs):
                return c
        if len(self.by_name.get(t, [])) == 1:
            return self.by_name[t][0]
        # A shortened path, as a README writes it (`Gpu/Plan.lean`, `kernels/`):
        # the one file or directory whose path ends with it.
        for pool in (self.files, sorted(self.dirs)):
            ends = [x for x in pool if x.endswith("/" + t)]
            if len(ends) == 1:
                return ends[0]
        return None

    def href(self, target: str, depth: int) -> str:
        """A link from a page `depth` levels below the root to a file (its
        page) or a directory (its section of the code index). A README is
        shown in its directory's section, so it links there."""
        home = "../" * depth + "index.html" if depth else ""
        if target in self.files and target.rsplit("/", 1)[-1].lower() != "readme.md":
            return "../" * depth + page_path(target)
        if target in self.files:  # a README: its directory
            target = target.rsplit("/", 1)[0] if "/" in target else ""
        # A directory with no files of its own (.github): its first subdirectory that has some.
        sections = {f.rsplit("/", 1)[0] if "/" in f else "" for f in self.files}
        if target not in sections:
            target = min(d for d in sections if d.startswith(target + "/"))
        return f"{home}#code-{slug(target)}"


# ---------------------------------------------------------------- the text

def link_numbers(text: str) -> str:
    """Chapter references become links: 'chapter 10' -> [chapter 10](#ch-10);
    in 'chapters 10 to 12', each number. Code stays as it is, and so do lines
    with a web address: in a reference, "chapter 6" is another book's."""
    def link(m: re.Match) -> str:
        word, numbers = m.group(1), m.group(2)
        if word.lower() == "chapter" and numbers.isdigit():
            return f"[{word} {numbers}](#ch-{numbers})"
        return word + " " + re.sub(r"\d+", lambda n: f"[{n.group()}](#ch-{n.group()})", numbers)

    parts = re.split(r"(^ *```.*?^ *```$|(?<=\n\n)(?: {4}[^\n]*\n?)+|^[^\n]*<http[^\n]*$|`[^`]*`)", text, flags=re.MULTILINE | re.DOTALL)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<![\[\w])([Cc]hapters?)[ \n](\d+(?:(?:,[ \n]|[ \n](?:and|or|to)[ \n])\d+)*)\b(?!\])",
                          link, parts[i])
    return "".join(parts)


DOC_TARGETS = {"README.md": "#contents", "glossary.md": "#glossary", "verification.md": "#checked", "answers.md": "#answers"}


def doc_anchor(path: str) -> str | None:
    """The view that shows a file of docs/, given its path from the root."""
    if path == "docs":
        return "#contents"
    if not path.startswith("docs/"):
        return None
    name = path.removeprefix("docs/")
    if m := re.match(r"(\d\d)-[\w-]+\.md$", name):
        return f"#ch-{int(m.group(1))}"
    return DOC_TARGETS.get(name)


def render(markdown: str, site: Site, view: tuple[str, str] | None, base: str = "docs") -> str:
    """Markdown to HTML for a view of index.html. Tables scroll in their own
    box; links to the docs go to their views; links and `code` naming a
    repository file go to its code page, and are recorded as mentions."""
    out = md.render(link_numbers(markdown))
    out = out.replace("<table>", '<div class="scroll" role="region" aria-label="Table"><table>')
    out = out.replace("</table>", "</table></div>")

    def mention(target: str) -> None:
        if view:
            site.mentions[target][view[0]] = view[1]

    def rewrite_link(m: re.Match) -> str:
        url, label = m.group(1), m.group(2)
        if url.startswith(("http:", "https:", "#", "mailto:")):
            return m.group(0)
        name = url.split("#")[0]
        if anchor := doc_anchor(normalize(f"{base}/{name}")):
            if m2 := re.search(r"answers\.md#chapter-(\d+)$", url):  # GitHub's name for that heading
                anchor = f"#answers-{m2.group(1)}"
            return f'<a href="{anchor}">{label}</a>'
        target = site.find(name, base)
        if target is None:
            return label
        mention(target)
        return f'<a href="{site.href(target, 0)}">{label}</a>'

    out = re.sub(r'<a href="([^"]*)">(.*?)</a>', rewrite_link, out)

    def link_code(segment: str) -> str:
        def one(m: re.Match) -> str:
            if anchor := doc_anchor(html.unescape(m.group(1)).strip().rstrip("/")):
                return f'<a href="{anchor}">{m.group(0)}</a>'
            target = site.find(html.unescape(m.group(1)), base)
            if target is None:
                return m.group(0)
            mention(target)
            return f'<a href="{site.href(target, 0)}">{m.group(0)}</a>'
        return re.sub(r"<code>([^<\n]+)</code>", one, segment)

    # Only outside links and code blocks: <pre> blocks and existing <a>s stay as they are.
    pieces = re.split(r"(<pre[ >].*?</pre>|<a [^>]*>.*?</a>)", out, flags=re.DOTALL)
    return "".join(p if i % 2 else link_code(p) for i, p in enumerate(pieces))


def figure(name: str, caption: str, label: str, site: Site, view: tuple[str, str]) -> str:
    """An SVG drawing with its caption. The drawing scales down to the column
    but never above its own size, and scrolls sideways on narrow screens."""
    svg = (SITE / "figures" / f"{name}.svg").read_text().strip()
    width = re.search(r'<svg[^>]* width="(\d+)"', svg).group(1)
    svg = svg.replace("<svg ", f'<svg style="max-width: {width}px" ', 1)
    caption_html = render(caption, site, view).strip().removeprefix("<p>").removesuffix("</p>")
    return (f'<figure class="fig">\n<div class="scroll" role="region" aria-label="{label}">{svg}</div>\n'
            f'<figcaption><span class="fig-label">{label}</span> {caption_html}</figcaption>\n</figure>\n')


@dataclass
class View:
    id: str
    title: str  # the heading, as shown
    label: str  # how a mention names it: "chapter 3"
    part: str
    body: str  # Markdown, without the title line
    number: int = 0


def introduction() -> tuple[str, str, dict[int, str]]:
    """From docs/README.md: the text before the contents, the text after them,
    and the title of the part that starts at each chapter number."""
    text = (DOCS / "README.md").read_text()
    before, contents = text.split("\n## Contents\n")
    list_end = contents.index("[Glossary](glossary.md)")
    parts = {int(n): title for title, n in re.findall(r"^### (.+)\n+(\d+)\. ", contents[:list_end], re.MULTILINE)}
    return (before[before.index("\n", before.index("### ")):].strip(),
            contents[list_end:].split("\n", 1)[1].strip(), parts)


def load_chapters(parts: dict[int, str]) -> list[View]:
    found, part = [], ""
    for path in sorted(DOCS.glob("[0-9][0-9]-*.md")):
        n = int(path.name[:2])
        part = parts.get(n, part)
        heading, _, body = path.read_text().partition("\n")
        title = heading.removeprefix(f"# {n}. ").strip()
        found.append(View(f"ch-{n}", f"{n}. {title}", f"chapter {n}", part, body.strip(), n))
    return found


def chapter_html(v: View, site: Site) -> str:
    """A chapter's text, with its figures in place."""
    pieces, count, last = [], 0, 0
    for m in FIGURE.finditer(v.body):
        count += 1
        pieces.append(render(v.body[last:m.start()], site, (v.id, v.label)))
        pieces.append(figure(m.group(1), m.group(2), f"Figure {v.number}.{count}", site, (v.id, v.label)))
        last = m.end()
    pieces.append(render(v.body[last:], site, (v.id, v.label)))
    return "".join(pieces)


def view_html(v: View, body_html: str, prev: View | None, next_: View | None, up: tuple[str, str]) -> str:
    pager = []
    if prev:
        pager.append(f'<a class="prev" href="#{prev.id}"><span>Previous</span> {html.escape(prev.title)}</a>')
    pager.append(f'<a class="up" href="#{up[0]}">{up[1]}</a>')
    if next_:
        pager.append(f'<a class="next" href="#{next_.id}"><span>Next</span> {html.escape(next_.title)}</a>')
    return (f'<section class="view" id="{v.id}" aria-labelledby="{v.id}-title">\n'
            f'<header class="chapter-head"><p class="part">{html.escape(v.part)}</p>\n'
            f'<h2 id="{v.id}-title" class="title" tabindex="-1">'
            f'<span class="num">{v.number}</span><span class="sr">. </span>'
            f'<span class="t">{html.escape(v.title.split(". ", 1)[1])}</span></h2></header>\n' + body_html +
            f'<nav class="pager" aria-label="Previous and next">{"".join(pager)}</nav>\n</section>\n')


def simple_view(id_: str, title: str, body_html: str, back: tuple[str, str] = ("contents", "Contents")) -> str:
    return (f'<section class="view" id="{id_}" aria-labelledby="{id_}-title">\n'
            f'<h2 id="{id_}-title" class="title" tabindex="-1">{html.escape(title)}</h2>\n{body_html}'
            f'<nav class="pager" aria-label="Back"><a class="up" href="#{back[0]}">{back[1]}</a></nav>\n</section>\n')


def contents_html(intro: str, after: str, chapters: list[View], site: Site) -> str:
    out = ['<div class="hero">\n<h2 id="contents-title" class="title" tabindex="-1">The LeanGrad Book</h2>\n'
           '<p class="lede">Machine learning and GPU computing, from first principles.</p>\n'
           '<p class="actions"><a class="btn btn--primary" href="#ch-1">Start with chapter 1</a>'
           '<a class="btn" href="leangrad.pdf">Read the PDF</a>'
           '<a class="btn" href="leangrad.epub">EPUB for e-readers</a></p>\n'
           f'<div class="sign">{sign()}</div>\n</div>',
           render(intro, site, None)]
    part = None
    for ch in chapters:
        if ch.part != part:
            if part is not None:
                out.append("</ol>")
            part = ch.part
            number, _, name = part.partition(": ")
            out.append(f'<h3 class="part-head"><span class="kicker">{html.escape(number)}</span>'
                       f'<span class="sr">: </span>{html.escape(name)}</h3>\n<ol class="toc">')
        out.append(f'<li><a href="#{ch.id}"><span class="num">{ch.number}</span> '
                   f'<span class="t">{html.escape(ch.title.split(". ", 1)[1])}</span>'
                   '<span class="leader"></span></a></li>')
    out.append("</ol>")
    out.append('<h3 class="part-head">Also on this site</h3>\n<ul class="toc plain">'
               '<li><a href="#code"><span class="t">The code</span>: every source file, with links to where the text '
               'explains it</a></li>'
               '<li><a href="#answers"><span class="t">Answers to the warm-ups</span></a></li>'
               '<li><a href="#glossary"><span class="t">Glossary</span></a></li>'
               '<li><a href="#checked"><span class="t">Checking this book</span></a></li></ul>')
    out.append(render(after, site, None))
    return ('<section class="view" id="contents" aria-labelledby="contents-title">\n' + "\n".join(out) +
            "\n</section>\n")


def glossary_html(glossary: str) -> str:
    entries = re.findall(r"^- \*\*(.+?)\*\*: (.+?)(?=\n- \*\*|\Z)", glossary, re.MULTILINE | re.DOTALL)
    items = "\n".join(f"<dt>{md.renderInline(term)}</dt><dd>{md.renderInline(' '.join(text.split()))}</dd>"
                      for term, text in entries)
    return f'<dl class="glossary">\n{items}\n</dl>\n'


def answers_html(text: str, site: Site) -> str:
    """The answers. Each "Chapter 5" heading links to its chapter, and gets an
    id, because the chapter's warm-ups link to it."""
    body = render(re.sub(r"\A# .*\n", "", text), site, None)
    return re.sub(r'<h2>(<a href="#ch-(\d+)">)', r'<h2 id="answers-\2">\1', body)


def code_index_html(site: Site) -> str:
    """The code view: each directory in reading order, its README (if any)
    rendered, then its files with their sizes."""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in site.files:
        by_dir[f.rsplit("/", 1)[0] if "/" in f else ""].append(f)
    order = [d for d in DIRECTORY_ORDER if d in by_dir] + sorted(d for d in by_dir if d not in DIRECTORY_ORDER)
    out = ['<p>Every source file of the repository, as of this build. Each page has line numbers and '
           'lists the chapters that explain the file. To run the code, clone '
           f'<a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>; each chapter says what to run.</p>',
           '<nav aria-label="Directories"><ul class="dirs">' +
           "".join(f'<li><a href="#code-{slug(d)}"><code>{html.escape(d or "/")}</code></a></li>' for d in order) +
           "</ul></nav>"]
    for d in order:
        files = by_dir[d]
        readme = next((f for f in files if f.rsplit("/", 1)[-1].lower() == "readme.md"), None)
        out.append(f'<section class="dir" id="code-{slug(d)}" aria-labelledby="code-{slug(d)}-title">'
                   f'<h3 id="code-{slug(d)}-title"><code>{html.escape(d or "/")}</code></h3>')
        if readme:
            text = re.sub(r"\A# .*\n", "", (REPO / readme).read_text())  # its title repeats the directory
            out.append(f'<div class="readme">{render(text, site, None, base=d)}</div>')
        listed = [f for f in files if f != readme]
        if listed:
            out.append('<ul class="files">')
            for f in listed:
                lines = (REPO / f).read_text(errors="replace").count("\n")
                out.append(f'<li><a href="{page_path(f)}"><code>{html.escape(f.rsplit("/", 1)[-1])}</code></a> '
                           f'<span class="meta">{lines:,} lines</span></li>')
            out.append("</ul>")
        out.append("</section>")
    return simple_view("code", "The code", "\n".join(out))


# ---------------------------------------------------------------- pages

# The sign, drawn cell by cell like the other Mansus bitmaps: a nabla, the
# gradient, over the dithered ghost of the delta it was before it turned around.
NABLA = ["##############", "##############", ".##........##.", ".##........##.", "..##......##..", "..##......##..",
         "...##....##...", "...##....##...", "....##..##....", "....##..##....", ".....####.....", ".....####....."]


def cells(rows: list[str], dx: float = 0, dy: float = 0, size: float = 1) -> str:
    """A path that fills the inked cells of a bitmap, each a square of `size`."""
    return "".join(f"M{x + dx} {y + dy}h{size}v{size}h-{size}z"
                   for y, row in enumerate(rows) for x, c in enumerate(row) if c == "#")


def sign() -> str:
    """The sign as SVG in currentColor: the ink drawn whole, and the ghost,
    four cells right and two down, as one square in four."""
    ghost = "".join(cells(NABLA[::-1], 4 + i, 2 + j, 0.25) for i in (0, 0.5) for j in (0, 0.5))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 18 14" shape-rendering="crispEdges" '
            f'aria-hidden="true" focusable="false">'
            f'<path d="{ghost}" fill="currentColor"/><path d="{cells(NABLA)}" fill="currentColor"/></svg>')


def favicon() -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-1 -2 16 16" shape-rendering="crispEdges">'
            f'<rect x="-1" y="-2" width="16" height="16" fill="#e4e2db"/>'
            f'<path d="{cells(NABLA)}" fill="#141414"/></svg>\n')


def header(depth: int) -> str:
    home = "../" * depth + "index.html" if depth else ""
    return f"""<a class="skip" href="#main">Skip to the text</a>
<header class="chrome">
<a class="wordmark" href="{home}#contents">leangrad</a>
<nav aria-label="Site">
<a href="{home}#contents">Book</a>
<a href="{home}#code">Code</a>
<a href="{home}#glossary">Glossary</a>
</nav>
<button type="button" id="theme">Theme: system</button>
</header>
"""


def document(title: str, body: str, depth: int) -> str:
    up = "../" * depth
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}">
<link rel="stylesheet" href="{up}style.css">
<link rel="icon" href="{up}favicon.svg" type="image/svg+xml">
</head>
<body>
{header(depth)}{body}<footer class="site">
<p>The LeanGrad book and every source file of the repository, generated from
<a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>. Every measurement was made on the machine the
book describes (a Radeon 8060S); <a href="{up}index.html#checked">how this book was checked</a>.</p>
</footer>
<script src="{up}app.js"></script>
</body>
</html>
"""


def code_page(path: str, site: Site) -> str:
    depth = page_path(path).count("/")
    up = "../" * depth
    text = (REPO / path).read_text(errors="replace")
    name = path.rsplit("/", 1)[-1]
    directory = path.rsplit("/", 1)[0] if "/" in path else ""
    if path.endswith(".md"):
        content = render(text, site, None, base=directory)
        # This page sits deeper than index.html: point its links there.
        content = re.sub(r'href="(#[^"]*)"', rf'href="{up}index.html\1"', content)
        content = re.sub(r'href="(code/[^"]*)"', rf'href="{up}\1"', content)
        content = f'<div class="readme">{content}</div>'
    else:
        lexer = get_lexer_by_name(NAMED.get(name) or LANGUAGE.get(Path(name).suffix, "text"), stripnl=False)
        formatter = HtmlFormatter(linenos="table", lineanchors="L", anchorlinenos=True, cssclass="hl", wrapcode=True)
        code = highlight(text, lexer, formatter)
        # Line numbers link to their line, but stay out of the tab order:
        # tabbing through hundreds of them would bury the rest of the page.
        code = code.replace('<a href="#L-', '<a tabindex="-1" href="#L-')
        content = (f'<div class="scroll code" role="region" aria-label="Source of {html.escape(path)}">'
                   f'{code}</div>')
    explained = dict(site.mentions.get(directory, {})) if directory else {}
    explained.update(site.mentions.get(path, {}))
    refs = ""
    if explained:
        links = ", ".join(f'<a href="{up}index.html#{vid}">{html.escape(label)}</a>'
                          for vid, label in sorted(explained.items(), key=lambda e: int(e[0].removeprefix("ch-"))))
        refs = f'<p class="refs">Explained in {links}.</p>'
    if path in OTHER_LANGUAGE:
        language, twin = OTHER_LANGUAGE[path]
        refs += (f'<p class="refs">The same in {language}: '
                 f'<a href="{site.href(twin, depth)}"><code>{html.escape(twin)}</code></a>.</p>')
    crumbs = [f'<a href="{up}index.html#code">Code</a>']
    if directory:
        parts = directory.split("/")
        crumbs += [f'<a href="{site.href("/".join(parts[:i + 1]), depth)}">{html.escape(p)}</a>'
                   for i, p in enumerate(parts)]
    body = (f'<main id="main" tabindex="-1" class="code-page">\n<p class="crumbs">{" / ".join(crumbs)}</p>\n'
            f'<h1 class="file">{html.escape(name)}</h1>\n'
            f'<p class="meta">{text.count(chr(10)):,} lines · <a href="{REPO_URL}/blob/main/{path}">on GitHub</a></p>\n'
            f'{refs}\n{content}\n</main>\n')
    return document(f"{path} · The LeanGrad Book", body, depth)


def main() -> int:
    site = Site(sources())
    if missing_twins := [f for pair in TWINS.items() for f in pair if f not in site.files]:
        sys.exit(f"TWINS names files that don't exist: {missing_twins}")
    intro, after, parts = introduction()
    chapters = load_chapters(parts)
    views = [contents_html(intro, after, chapters, site)]
    # The PDF and the EPUB hold the same sections as the site, without the code.
    book = [ebook.Section("about", "About this book", render(f"{intro}\n\n{after}", site, None))]
    for i, ch in enumerate(chapters):
        body = chapter_html(ch, site)
        book.append(ebook.Section(ch.id, ch.title, body, ch.part))
        views.append(view_html(ch, body, chapters[i - 1] if i else None,
                               chapters[i + 1] if i + 1 < len(chapters) else None, ("contents", "Contents")))
    checked = re.sub(r"\A# .*\n", "", (DOCS / "verification.md").read_text())
    for id_, title, body in (
            ("answers", "Answers to the warm-ups", answers_html((DOCS / "answers.md").read_text(), site)),
            ("glossary", "Glossary", glossary_html((DOCS / "glossary.md").read_text())),
            ("checked", "Checking this book", render(checked, site, None))):
        book.append(ebook.Section(id_, title, body))
        views.append(simple_view(id_, title, body))
    views.append(code_index_html(site))

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code").mkdir(parents=True)
    shutil.copy(SITE / "style.css", OUT / "style.css")
    shutil.copy(SITE / "app.js", OUT / "app.js")
    (OUT / "favicon.svg").write_text(favicon())
    main_html = ('<main id="main" tabindex="-1">\n<p class="missing" id="missing" hidden>'
                 'There is no page at that address. Here are the contents.</p>\n' + "".join(views) + "</main>\n")
    (OUT / "index.html").write_text(document("The LeanGrad Book", main_html, 0))
    # The server's page for an unknown address (Dockerfile: E404 in httpd.conf).
    # Its links are absolute, because it answers at any depth.
    missing = document("Not found · The LeanGrad Book",
                       '<main id="main" tabindex="-1">\n<h1 class="title">No page here</h1>\n'
                       '<p>There is no page at this address. The book starts at the '
                       '<a href="/index.html#contents">contents</a>; every source file is listed in '
                       '<a href="/index.html#code">the code</a>.</p>\n</main>\n', 0)
    missing = missing.replace('href="style.css"', 'href="/style.css"').replace('src="app.js"', 'src="/app.js"')
    missing = missing.replace('href="favicon.svg"', 'href="/favicon.svg"')
    missing = missing.replace('href="#', 'href="/index.html#').replace('href="/index.html#main"', 'href="#main"')
    (OUT / "404.html").write_text(missing)
    for path in site.files:
        target = OUT / page_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code_page(path, site))
    books = ebook.write(book, OUT, sign())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    figures = sum(len(FIGURE.findall(c.body)) for c in chapters)
    print(f"site/public: {len(chapters)} chapters, {figures} figures, "
          f"{len(site.files)} code pages, {size / 1024:.0f} KB")
    print(books)
    return 0


if __name__ == "__main__":
    sys.exit(main())
