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
NN-*.md for the chapters, answers.md, glossary.md, verification.md), the few
strings around it (titles, buttons, the footer) from site/text.toml, and the
code from the repository itself, so the site matches all three: rebuild after
changing any. With --edit it writes the same site for the book editor
(mansus-org/books; book.toml says how), where every text names the file and
lines it comes from:  build.py --edit --no-books --out <folder>
Inside the text, a file name in `backticks` links to its code page, "chapter 3"
links to its view, and a figure marker
    <!-- figure: tape | The perceptron's tape, forward and backward -->
becomes the drawing site/figures/tape.svg with a numbered caption (on
GitHub the markers are invisible comments).
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

import ebook
import run

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
DOCS = REPO / "docs"
OUT = SITE / "public"
REPO_URL = "https://github.com/mansus-org/leangrad"
FONTS = ("https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:ital,wght@0,200..800;1,200..800"
         "&family=Atkinson+Hyperlegible+Mono:ital,wght@0,200..800;1,200..800&display=swap")
FIGURE = re.compile(r"^<!-- figure: (\S+) \| (.+?) -->$", re.MULTILINE)

TEXT: dict[str, dict[str, str]] = {}  # site/text.toml, read by build()
MENU: list[tuple[int, str, str]] = []  # the chapters, for every page's menu: (number, title, part), set by build()
EDIT = False  # the editor's build (mansus-org/books): every text says where it comes from
MINE: set[str] = set()  # the modules the book saves in python/mine/ (run.py), set by build()
RUN_CONFIG = "{}"  # for site/run.js: its strings and where the datasets are, set by build()


def text(key: str) -> str:
    """A string of site/text.toml, escaped for HTML: text("nav.book")."""
    section, name = key.split(".")
    return html.escape(TEXT[section][name])


def inline(key: str, **html_for: str) -> str:
    """A string of site/text.toml as inline Markdown, each {name} replaced by html_for[name]."""
    section, name = key.split(".")
    out = md.renderInline(TEXT[section][name])
    for placeholder, value in html_for.items():
        out = out.replace("{" + placeholder + "}", value)
    return out


def src(file: str, first: int, last: int | None = None) -> str:
    """In the editor's build, the attributes that name lines `first` to `last` of
    a file (counted from 1) as where a text comes from; elsewhere nothing."""
    return f' data-src="{file}" data-lines="{first}-{last or first}"' if EDIT else ""


def key_src(key: str) -> str:
    """In the editor's build, the attributes that name a string of site/text.toml."""
    return f' data-src="site/text.toml" data-key="{key}"' if EDIT else ""


def aligned_comments(spans: str) -> str:
    """Comments go to the text face (style.css), except one whose own spaces
    line things up (two or more inside it): it stays in the mono, or its
    columns would fall apart."""
    def one(m: re.Match) -> str:
        aligned = " aligned" if re.search(r"\S {2,}\S", html.unescape(m.group(2))) else ""
        return f'<span class="{m.group(1)}{aligned}">{m.group(2)}</span>'
    return re.sub(r'<span class="(c|c1|cm|cs|cd)">(.*?)</span>', one, spans, flags=re.S)


COMMAND = re.compile(r"(?:\$ )?(?:cd|uv|lake|nix-shell|nix-build|nix|python3?|git|make|pip|curl|export)\b|(?:\$ )?\./")


def shell(code: str) -> str | None:
    """A shell block as spans, or None if it isn't one: a session ("$ " lines,
    each followed by its output) or commands one to a line. A command is
    bold, its prompt apart, and a "# comment" is a comment like Python's."""
    lines = code.rstrip("\n").split("\n")
    session = lines[0].startswith("$ ")
    if not session and not all(not ln.strip() or COMMAND.match(ln) or ln.lstrip().startswith("#") for ln in lines):
        return None
    out = []
    for line in lines:
        if session and not line.startswith("$ "):
            out.append(f'<span class="go">{html.escape(line)}</span>' if line else "")
            continue
        prompt = line.startswith("$ ")
        line = line[2:] if prompt else line
        hash_ = re.search(r"(?:^|\s)#", line)
        command, comment = (line[:hash_.start()], line[hash_.start():]) if hash_ else (line, "")
        lead = len(comment) - len(comment.lstrip())
        out.append(('<span class="gp">$ </span>' if prompt else "") +
                   (f'<span class="cmd">{html.escape(command)}</span>' if command.strip() else html.escape(command)) +
                   html.escape(comment[:lead]) + (f'<span class="c1">{html.escape(comment[lead:])}</span>' if comment else ""))
    return aligned_comments("\n".join(out) + "\n")


def highlight_block(code: str, language: str, _attrs: str) -> str:
    """Colour a ``` block that names its language, or a shell block (a "$ "
    session, or commands) that names none; "" leaves it plain."""
    if language in ("", "sh", "bash", "shell", "console") and (spans := shell(code)) is not None:
        return f'<pre class="hl" data-lang="Shell"><code>{spans}</code></pre>\n'
    lexer, label = {"python": ("python", "Python"), "pycon": ("pycon", "Python session"), "lean": ("lean4", "Lean"),
                    "glsl": ("glsl", "GLSL"), "nix": ("nix", "Nix"), "c": ("c", "C")}.get(language, (None, ""))
    if lexer is None:
        return ""
    spans = aligned_comments(highlight(code, get_lexer_by_name(lexer, stripnl=False), HtmlFormatter(nowrap=True)))
    return f'<pre class="hl" data-lang="{label}"><code>{spans}</code></pre>\n'


md = MarkdownIt("commonmark", {"highlight": highlight_block}).enable("table")


def code_block(self, tokens, idx, options, env) -> str:
    """An indented block (no ``` to name a language): a shell block is
    coloured as a fenced one would be, anything else is left plain."""
    code = tokens[idx].content
    if (spans := shell(code)) is not None:
        return f'<pre class="hl" data-lang="Shell"><code>{spans}</code></pre>\n'
    return f"<pre><code>{html.escape(code)}</code></pre>\n"


md.add_render_rule("code_block", code_block)
md.core.ruler.push("run", run.mark)  # where each Python block is saved, and how it runs
default_fence = md.renderer.rules["fence"]


def fence(self, tokens, idx, options, env) -> str:
    """A ``` block. Python is highlighted as any language, and says whether
    the page can run it (site/run.js); an exercise's three parts become the
    code to complete, the checks, and the answer (hidden until asked for)."""
    token = tokens[idx]
    if token.info.split()[:1] != ["python"]:
        return default_fence(tokens, idx, options, env)
    meta, code = token.meta or {}, token.content
    pre = highlight_block(code, "python", "")
    if name := meta.get("exercise"):
        return (f'<div class="exercise" id="exercise-{name}" data-exercise="{name}" data-file="{meta.get("file", "")}">\n'
                f'<p class="exercise-head"><span class="on-web"{key_src("run.exercise")}>{inline("run.exercise")}</span>'
                f'<span class="in-print"{key_src("run.exercise_print")}>'
                f'{inline("run.exercise_print", file=f"<code>python/{meta.get("file", "")}</code>")}</span></p>\n'
                + pre.replace('<pre class="hl"', '<pre class="hl exercise-code"', 1) + "</div>\n")
    if name := meta.get("check"):
        return (f'<div class="exercise-checks" data-checks="{name}">\n'
                f'<p class="exercise-label"{key_src("run.checks")}>{text("run.checks")}</p>\n{pre}</div>\n')
    if name := meta.get("solution"):
        return f'<template class="exercise-answer" data-answer="{name}">{pre}</template>\n'
    return pre.replace('<pre class="hl" data-lang="Python"',
                       '<pre class="hl" data-lang="Python"' + run.attributes(meta, code, MINE), 1)


md.add_render_rule("fence", fence)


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
        gap = m.group(0)[len(word)]  # a space or a line break: keep it, so lines keep their numbers
        if word.lower() == "chapter" and numbers.isdigit():
            return f"[{word}{gap}{numbers}](#ch-{numbers})"
        return word + gap + re.sub(r"\d+", lambda n: f"[{n.group()}](#ch-{n.group()})", numbers)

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


def blocks(markdown: str, where: tuple[str, int]) -> str:
    """md.render, each top-level block (paragraph, heading, list, table, code)
    in a div naming its lines: the editor's build. `where` is the file and the
    line number of the Markdown's first line in it."""
    file, first = where
    env: dict = {}
    out, group = [], []
    for token in md.parse(markdown, env):
        group.append(token)
        if token.level == 0 and token.nesting != 1:  # a top-level block ends here
            html_ = md.renderer.render(group, md.options, env)
            if group[0].map:
                a, b = group[0].map
                html_ = f'<div class="src"{src(file, first + a, first + b - 1)}>{html_}</div>\n'
            out.append(html_)
            group = []
    return "".join(out)


def render(markdown: str, site: Site, view: tuple[str, str] | None, base: str = "docs",
           where: tuple[str, int] | None = None) -> str:
    """Markdown to HTML for a view of index.html. Tables scroll in their own
    box; links to the docs go to their views; links and `code` naming a
    repository file go to its code page, and are recorded as mentions.
    `where` (file, first line) lets the editor's build name each block's lines."""
    markdown = link_numbers(markdown)
    out = blocks(markdown, where) if EDIT and where else md.render(markdown)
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
    return reference_lines(breakable_paths(run.commands("".join(p if i % 2 else link_code(p) for i, p in enumerate(pieces)))))


def reference_lines(out: str) -> str:
    """"Read:", "Run:", "Lean:" and the like say where the code is: mostly
    code, so they stay left-aligned when the prose around them is justified
    (justifying would stretch the spaces inside a command). So do references
    that print their URL."""
    out = re.sub(r"<(p|li)((?: [^>]*)?)><strong>((?:From )?(?:Read|Run|Code|Write|Lean|Python)):</strong>",
                 lambda m: f'<{m.group(1)} class="code-refs"{m.group(2)}><strong>{m.group(3)}:</strong>', out)
    # A reference that prints its URL ("Further reading") stays left-aligned too:
    # a long address can't be split nicely, and the line before it would gape.
    return re.sub(r"<li((?: [^>]*)?)>(?=(?:(?!</?li[ >]).)*?>https?://)", r'<li class="cites"\1>', out, flags=re.S)


def breakable_paths(out: str) -> str:
    """A path in inline code may break after a slash (<wbr>, which copying
    ignores), so a justified line doesn't open gaps before a long one. After
    link_code, which reads the code's text; code blocks are left alone."""
    def one(m: re.Match) -> str:
        return "<code>" + re.sub(r"/(?=[^/])", "/<wbr>", m.group(1)) + "</code>"
    pieces = re.split(r"(<pre[ >].*?</pre>)", out, flags=re.DOTALL)
    return "".join(p if i % 2 else re.sub(r"<code>([^<\n]+)</code>", one, p) for i, p in enumerate(pieces))


def figure(name: str, caption: str, label: str, site: Site, view: tuple[str, str], attrs: str = "") -> str:
    """An SVG drawing with its caption. The drawing scales down to the column
    but never above its own size, and scrolls sideways on narrow screens."""
    svg = (SITE / "figures" / f"{name}.svg").read_text().strip()
    width = re.search(r'<svg[^>]* width="(\d+)"', svg).group(1)
    svg = svg.replace("<svg ", f'<svg style="max-width: {width}px" ', 1)
    caption_html = render(caption, site, view).strip().removeprefix("<p>").removesuffix("</p>")
    return (f'<figure class="fig"{attrs}>\n<div class="scroll" role="region" aria-label="{label}">{svg}</div>\n'
            f'<figcaption><span class="fig-label">{label}</span> {caption_html}</figcaption>\n</figure>\n')


@dataclass
class View:
    id: str
    title: str  # the heading, as shown
    label: str  # how a mention names it: "chapter 3"
    part: str
    body: str  # Markdown, without the title line
    number: int = 0
    file: str = ""  # where it comes from, from the repository's root
    first: int = 0  # the line of the file where `body` starts, counted from 1
    part_line: int = 0  # the line of docs/README.md that names its part


def line_of(text: str, index: int) -> int:
    """The line (counted from 1) of the character at `index`."""
    return text.count("\n", 0, index) + 1


def introduction() -> tuple[tuple[str, int], tuple[str, int], dict[int, tuple[str, int]]]:
    """From docs/README.md: the text before the contents and the text after
    them, each with the line it starts on, and for each chapter number that
    starts a part, the part's title and its line."""
    text = (DOCS / "README.md").read_text()
    before, contents = text.split("\n## Contents\n")
    start = len(before) + len("\n## Contents\n")
    list_end = contents.index("[Glossary](glossary.md)")
    parts = {int(m.group(2)): (m.group(1), line_of(text, start + m.start()))
             for m in re.finditer(r"^### (.+)\n+(\d+)\. ", contents[:list_end], re.MULTILINE)}
    intro = before[before.index("\n", before.index("### ")):].strip()
    after = contents[list_end:].split("\n", 1)[1].strip()
    return (intro, line_of(text, text.index(intro))), (after, line_of(text, text.index(after))), parts


def load_chapters(parts: dict[int, tuple[str, int]]) -> list[View]:
    found, part = [], ("", 0)
    for path in sorted(DOCS.glob("[0-9][0-9]-*.md")):
        n = int(path.name[:2])
        part = parts.get(n, part)
        heading, _, rest = path.read_text().partition("\n")
        title = heading.removeprefix(f"# {n}. ").strip()
        body = rest.strip()
        first = 2 + rest.count("\n", 0, rest.index(body[0])) if body else 2
        found.append(View(f"ch-{n}", f"{n}. {title}", f"chapter {n}", part[0], body, n,
                          f"docs/{path.name}", first, part[1]))
    return found


def chapter_html(v: View, site: Site) -> str:
    """A chapter's text, with its figures in place."""
    pieces, count, last = [], 0, 0
    for m in FIGURE.finditer(v.body):
        count += 1
        pieces.append(render(v.body[last:m.start()], site, (v.id, v.label),
                             where=(v.file, v.first + v.body.count("\n", 0, last))))
        pieces.append(figure(m.group(1), m.group(2), f"Figure {v.number}.{count}", site, (v.id, v.label),
                             src(v.file, v.first + v.body.count("\n", 0, m.start())) +
                             (f' data-figure="{m.group(1)}"' if EDIT else "")))
        last = m.end()
    pieces.append(render(v.body[last:], site, (v.id, v.label), where=(v.file, v.first + v.body.count("\n", 0, last))))
    return "".join(pieces)


def view_html(v: View, body_html: str, prev: View | None, next_: View | None, up: tuple[str, str]) -> str:
    pager = []
    if prev:
        pager.append(f'<a class="prev" href="#{prev.id}"><span{key_src("nav.previous")}>{text("nav.previous")}</span> '
                     f'{html.escape(prev.title)}</a>')
    pager.append(f'<a class="up" href="#{up[0]}"{key_src(up[1])}>{text(up[1])}</a>')
    if next_:
        pager.append(f'<a class="next" href="#{next_.id}"><span{key_src("nav.next")}>{text("nav.next")}</span> '
                     f'{html.escape(next_.title)}</a>')
    return (f'<section class="view" id="{v.id}" aria-labelledby="{v.id}-title">\n'
            f'<header class="chapter-head"><p class="part"{src("docs/README.md", v.part_line)}>{html.escape(v.part)}</p>\n'
            f'<h2 id="{v.id}-title" class="title" tabindex="-1">'
            f'<span class="num">{v.number}</span><span class="sr">. </span>'
            f'<span class="t"{src(v.file, 1)}>{html.escape(v.title.split(". ", 1)[1])}</span></h2></header>\n' + body_html +
            f'<nav class="pager" aria-label="Previous and next">{"".join(pager)}</nav>\n</section>\n')


def simple_view(id_: str, title_key: str, body_html: str, back: tuple[str, str] = ("contents", "nav.contents")) -> str:
    return (f'<section class="view" id="{id_}" aria-labelledby="{id_}-title">\n'
            f'<h2 id="{id_}-title" class="title" tabindex="-1"{key_src(title_key)}>{text(title_key)}</h2>\n{body_html}'
            f'<nav class="pager" aria-label="Back"><a class="up" href="#{back[0]}"{key_src(back[1])}>{text(back[1])}</a>'
            '</nav>\n</section>\n')


def contents_html(intro: tuple[str, int], after: tuple[str, int], chapters: list[View], site: Site) -> str:
    readme = "docs/README.md"
    out = ['<div class="hero">\n'
           f'<h2 id="contents-title" class="title" tabindex="-1"{key_src("book.title")}>{text("book.title")}</h2>\n'
           f'<p class="lede"{key_src("book.subtitle")}>{text("book.subtitle")}.</p>\n'
           f'<p class="actions"><a class="btn btn--primary" href="#ch-1"{key_src("contents.start")}>{text("contents.start")}</a>'
           f'<a class="btn" href="leangrad.pdf"{key_src("contents.pdf")}>{text("contents.pdf")}</a>'
           f'<a class="btn" href="leangrad.epub"{key_src("contents.epub")}>{text("contents.epub")}</a></p>\n'
           f'<div class="sign">{sign()}</div>\n</div>',
           render(intro[0], site, None, where=(readme, intro[1]))]
    part = None
    for ch in chapters:
        if ch.part != part:
            if part is not None:
                out.append("</ol>")
            part = ch.part
            number, _, name = part.partition(": ")
            out.append(f'<h3 class="part-head"{src(readme, ch.part_line)}><span class="kicker">{html.escape(number)}</span>'
                       f'<span class="sr">: </span>{html.escape(name)}</h3>\n<ol class="toc">')
        out.append(f'<li><a href="#{ch.id}"><span class="num">{ch.number}</span> '
                   f'<span class="t"{src(ch.file, 1)}>{html.escape(ch.title.split(". ", 1)[1])}</span>'
                   '<span class="leader"></span></a></li>')
    out.append("</ol>")
    out.append(f'<h3 class="part-head"{key_src("contents.also")}>{text("contents.also")}</h3>\n<ul class="toc plain">'
               f'<li><a href="#code"><span class="t"{key_src("contents.code")}>{text("contents.code")}</span>: '
               f'<span{key_src("contents.code_note")}>{text("contents.code_note")}</span></a></li>'
               f'<li><a href="#answers"><span class="t"{key_src("contents.answers")}>{text("contents.answers")}</span></a></li>'
               f'<li><a href="#glossary"><span class="t"{key_src("contents.glossary")}>{text("contents.glossary")}</span></a></li>'
               f'<li><a href="#checked"><span class="t"{key_src("contents.checked")}>{text("contents.checked")}</span></a></li></ul>')
    out.append(render(after[0], site, None, where=(readme, after[1])))
    return ('<section class="view" id="contents" aria-labelledby="contents-title">\n' + "\n".join(out) +
            "\n</section>\n")


def glossary_html(glossary: str) -> str:
    items = []
    for m in re.finditer(r"^- \*\*(.+?)\*\*: (.+?)(?=\n- \*\*|\Z)", glossary, re.MULTILINE | re.DOTALL):
        entry = f"<dt>{md.renderInline(m.group(1))}</dt><dd>{md.renderInline(' '.join(m.group(2).split()))}</dd>"
        if EDIT:  # a div may group a term with its description
            first = line_of(glossary, m.start())
            entry = f'<div{src("docs/glossary.md", first, first + m.group(0).rstrip().count(chr(10)))}>{entry}</div>'
        items.append(entry)
    items = "\n".join(items)
    return f'<dl class="glossary">\n{items}\n</dl>\n'


def answers_html(text: str, site: Site) -> str:
    """The answers. Each "Chapter 5" heading links to its chapter, and gets an
    id, because the chapter's warm-ups link to it."""
    body = render(re.sub(r"\A# .*\n", "", text), site, None, where=("docs/answers.md", 2))
    return re.sub(r'<h2>(<a href="#ch-(\d+)">)', r'<h2 id="answers-\2">\1', body)


def code_index_html(site: Site) -> str:
    """The code view: each directory in reading order, its README (if any)
    rendered, then its files with their sizes."""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in site.files:
        by_dir[f.rsplit("/", 1)[0] if "/" in f else ""].append(f)
    order = [d for d in DIRECTORY_ORDER if d in by_dir] + sorted(d for d in by_dir if d not in DIRECTORY_ORDER)
    repo = f'<a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>'
    out = [f'<p{key_src("code.intro")}>{inline("code.intro", repo=repo)}</p>',
           '<nav aria-label="Directories"><ul class="dirs">' +
           "".join(f'<li><a href="#code-{slug(d)}"><code>{html.escape(d or "/")}</code></a></li>' for d in order) +
           "</ul></nav>"]
    for d in order:
        files = by_dir[d]
        readme = next((f for f in files if f.rsplit("/", 1)[-1].lower() == "readme.md"), None)
        out.append(f'<section class="dir" id="code-{slug(d)}" aria-labelledby="code-{slug(d)}-title">'
                   f'<h3 id="code-{slug(d)}-title"><code>{html.escape(d or "/")}</code></h3>')
        if readme:
            body = re.sub(r"\A# .*\n", "", (REPO / readme).read_text())  # its title repeats the directory
            out.append(f'<div class="readme">{render(body, site, None, base=d, where=(readme, 2))}</div>')
        listed = [f for f in files if f != readme]
        if listed:
            out.append('<ul class="files">')
            for f in listed:
                lines = (REPO / f).read_text(errors="replace").count("\n")
                out.append(f'<li><a href="{page_path(f)}"><code>{html.escape(f.rsplit("/", 1)[-1])}</code></a> '
                           f'<span class="meta">{lines:,} {text("code.lines")}</span></li>')
            out.append("</ul>")
        out.append("</section>")
    return simple_view("code", "code.title", "\n".join(out))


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


def menu(home: str) -> str:
    """The menu's panel: the book's views, its chapters by part, and the theme."""
    views = (("contents", "nav.book"), ("code", "nav.code"), ("glossary", "nav.glossary"),
             ("answers", "contents.answers"), ("checked", "contents.checked"))
    out = ['<ul class="menu-views">'] + [f'<li><a href="{home}#{v}"{key_src(k)}>{text(k)}</a></li>' for v, k in views]
    out.append("</ul>")
    part = None
    for number, title, part_name in MENU:
        if part_name != part:
            out.append(("</ol>" if part is not None else "") + f'<p class="menu-part">{html.escape(part_name)}</p>'
                       '<ol class="menu-chapters">')
            part = part_name
        out.append(f'<li><a href="{home}#ch-{number}"><span class="num">{number}</span>'
                   f'<span class="t">{html.escape(title)}</span></a></li>')
    out.append("</ol>" if MENU else "")
    out.append(f'<div class="menu-theme" role="group" aria-labelledby="theme-label">'
               f'<span id="theme-label"{key_src("nav.theme")}>{text("nav.theme")}</span>' +
               "".join(f'<button type="button" data-mode="{m}" aria-pressed="{str(m == "system").lower()}"'
                       f'{key_src("nav." + m)}>{text("nav." + m)}</button>' for m in ("system", "light", "dark")) +
               "</div>")
    return "".join(out)


def header(depth: int) -> str:
    """No bar: the sign and the wordmark open the page and scroll away with it;
    the menu's button stays in the corner (site/DESIGN.md, "The top")."""
    home = "../" * depth + "index.html" if depth else ""
    return f"""<a class="skip" href="#main"{key_src("nav.skip")}>{text("nav.skip")}</a>
<header class="masthead">
<a class="wordmark" href="{home}#contents">{sign()}leangrad</a>
<details class="menu">
<summary><span class="menu-icon" aria-hidden="true"></span><span class="menu-open"{key_src("nav.menu")}>{text("nav.menu")}</span>\
<span class="menu-close"{key_src("nav.close")}>{text("nav.close")}</span></summary>
<nav class="menu-panel" aria-label="Site">{menu(home)}</nav>
</details>
</header>
"""


def document(title: str, body: str, depth: int) -> str:
    up = "../" * depth
    repo = f'<a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>'
    checked = f'<a href="{up}index.html#checked">{text("footer.checked")}</a>'
    editor = (f'<link rel="stylesheet" href="{up}edit.css">\n', f'<script src="{up}edit.js"></script>\n') if EDIT else ("", "")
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
<link rel="stylesheet" href="{up}run.css">
{editor[0]}</head>
<body>
{header(depth)}{body}<footer class="site">
<p{key_src("footer.text")}>{inline("footer.text", repo=repo, checked=checked)}</p>
</footer>
<script src="{up}app.js"></script>
<script type="application/json" id="run-config">{RUN_CONFIG}</script>
<script type="module" src="{up}run.js"></script>
{editor[1]}</body>
</html>
"""


def code_page(path: str, site: Site) -> str:
    depth = page_path(path).count("/")
    up = "../" * depth
    source = (REPO / path).read_text(errors="replace")
    name = path.rsplit("/", 1)[-1]
    directory = path.rsplit("/", 1)[0] if "/" in path else ""
    if path.endswith(".md"):
        content = render(source, site, None, base=directory, where=(path, 1))
        # This page sits deeper than index.html: point its links there.
        content = re.sub(r'href="(#[^"]*)"', rf'href="{up}index.html\1"', content)
        content = re.sub(r'href="(code/[^"]*)"', rf'href="{up}\1"', content)
        content = f'<div class="readme">{content}</div>'
    else:
        lexer = get_lexer_by_name(NAMED.get(name) or LANGUAGE.get(Path(name).suffix, "text"), stripnl=False)
        formatter = HtmlFormatter(linenos="table", lineanchors="L", anchorlinenos=True, cssclass="hl", wrapcode=True)
        code = aligned_comments(highlight(source, lexer, formatter))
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
        refs = f'<p class="refs">{text("code.explained")} {links}.</p>'
    if path in OTHER_LANGUAGE:
        language, twin = OTHER_LANGUAGE[path]
        refs += (f'<p class="refs">{text("code.same_in")} {language}: '
                 f'<a href="{site.href(twin, depth)}"><code>{html.escape(twin)}</code></a>.</p>')
    crumbs = [f'<a href="{up}index.html#code">Code</a>']
    if directory:
        parts = directory.split("/")
        crumbs += [f'<a href="{site.href("/".join(parts[:i + 1]), depth)}">{html.escape(p)}</a>'
                   for i, p in enumerate(parts)]
    body = (f'<main id="main" tabindex="-1" class="code-page">\n<p class="crumbs">{" / ".join(crumbs)}</p>\n'
            f'<h1 class="file">{html.escape(name)}</h1>\n'
            f'<p class="meta">{source.count(chr(10)):,} {text("code.lines")} · '
            f'<a href="{REPO_URL}/blob/main/{path}">{text("code.on_github")}</a></p>\n'
            f'{refs}\n{content}\n</main>\n')
    return document(f"{path} · {TEXT['book']['title']}", body, depth)


def build(out: Path = OUT, edit: bool = False, books: bool = True) -> str:
    """Write the site to `out`, and return what was built. `edit` makes the
    editor's build (mansus-org/books); `books` writes the PDF and the EPUB too."""
    global EDIT, TEXT, RUN_CONFIG
    EDIT = edit
    TEXT = tomllib.loads((SITE / "text.toml").read_text())
    MINE.clear()
    MINE.update(run.saved_modules(sorted(DOCS.glob("*.md"))))
    run.yours(sorted(DOCS.glob("[0-9][0-9]-*.md")), MINE)
    site = Site(sources())
    if missing_twins := [f for pair in TWINS.items() for f in pair if f not in site.files]:
        sys.exit(f"TWINS names files that don't exist: {missing_twins}")
    intro, after, parts = introduction()
    chapters = load_chapters(parts)
    MENU[:] = [(c.number, c.title.split(". ", 1)[1], c.part) for c in chapters]
    views = [contents_html(intro, after, chapters, site)]
    # The PDF and the EPUB hold the same sections as the site, without the code.
    book = [ebook.Section("about", "About this book", render(f"{intro[0]}\n\n{after[0]}", site, None))]
    for i, ch in enumerate(chapters):
        body = chapter_html(ch, site)
        book.append(ebook.Section(ch.id, ch.title, body, ch.part))
        views.append(view_html(ch, body, chapters[i - 1] if i else None,
                               chapters[i + 1] if i + 1 < len(chapters) else None, ("contents", "nav.contents")))
    checked = re.sub(r"\A# .*\n", "", (DOCS / "verification.md").read_text())
    for id_, key, body in (
            ("answers", "contents.answers", answers_html((DOCS / "answers.md").read_text(), site)),
            ("glossary", "contents.glossary", glossary_html((DOCS / "glossary.md").read_text())),
            ("checked", "contents.checked", render(checked, site, None, where=("docs/verification.md", 2)))):
        book.append(ebook.Section(id_, TEXT["contents"][key.split(".")[1]], body))
        views.append(simple_view(id_, key, body))
    views.append(code_index_html(site))

    if out.exists():
        shutil.rmtree(out)
    (out / "code").mkdir(parents=True)
    for name in ("style.css", "app.js", "run.css", "run.js", "run-worker.js"):  # the edit build refers to edit.css
        shutil.copy(SITE / name, out / name)                                     # and edit.js too: the editor serves them
    python, data = run.vendor(out)
    RUN_CONFIG = json.dumps({"text": TEXT["run"], "data": data}).replace("<", "\\u003c")
    (out / "favicon.svg").write_text(favicon())
    main_html = ('<main id="main" tabindex="-1">\n<p class="missing" id="missing" hidden>'
                 f'{text("contents.missing")}</p>\n' + "".join(views) + "</main>\n")
    (out / "index.html").write_text(document(TEXT["book"]["title"], main_html, 0))
    # The server's page for an unknown address (Dockerfile: E404 in httpd.conf).
    # Its links are absolute, because it answers at any depth.
    links = {"contents": f'<a href="/index.html#contents">{text("not_found.contents")}</a>',
             "code": f'<a href="/index.html#code">{text("not_found.code")}</a>'}
    missing = document(f"{TEXT['not_found']['page']} · {TEXT['book']['title']}",
                       f'<main id="main" tabindex="-1">\n<h1 class="title">{text("not_found.title")}</h1>\n'
                       f'<p>{inline("not_found.text", **links)}</p>\n</main>\n', 0)
    missing = missing.replace('href="style.css"', 'href="/style.css"').replace('src="app.js"', 'src="/app.js"')
    missing = missing.replace('href="run.css"', 'href="/run.css"').replace('src="run.js"', 'src="/run.js"')
    missing = missing.replace('href="favicon.svg"', 'href="/favicon.svg"')
    missing = missing.replace('href="#', 'href="/index.html#').replace('href="/index.html#main"', 'href="#main"')
    (out / "404.html").write_text(missing)
    for path in site.files:
        target = out / page_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code_page(path, site))
    written = ebook.write(book, out, sign()) if books else "no PDF or EPUB"
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    figures = sum(len(FIGURE.findall(c.body)) for c in chapters)
    return (f"{out.relative_to(REPO) if out.is_relative_to(REPO) else out}: {len(chapters)} chapters, {figures} figures, "
            f"{len(site.files)} code pages, {size / 1024:.0f} KB\n{python}\n{written}")


def main() -> int:
    import argparse
    args = argparse.ArgumentParser(description="Build the LeanGrad website (and its PDF and EPUB).")
    args.add_argument("--edit", action="store_true", help="for the book editor: every text names where it comes from")
    args.add_argument("--out", type=Path, default=OUT, help="where to write it (default site/public)")
    args.add_argument("--no-books", action="store_true", help="skip the PDF and the EPUB")
    opts = args.parse_args()
    print(build(opts.out.resolve(), edit=opts.edit, books=not opts.no_books))
    return 0


if __name__ == "__main__":
    sys.exit(main())
