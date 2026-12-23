"""Build the LeanGrad website: the book, the course, and every source file.

    cd python && uv run --group site ../site/build.py

Writes site/public/, which the Dockerfile serves as it is:

  index.html          one page with a view per part: the book (contents,
                      18 chapters, glossary), the course (14 lessons), the
                      code index, and how the book was checked. CSS shows the
                      view whose id is in the address (#ch-3, #lesson-8, #code)
  code/<path>.html    every source file of the repository, highlighted, with
                      line numbers, and links back to the chapters and lessons
                      that explain it
  style.css, app.js   the look (site/DESIGN.md) and the little script there is

The text comes from docs/ (book.md, README.md for the course, NN-*.md for
the lessons, verification.md) and the code from the repository itself, so the
site matches both: rebuild after changing either. Inside the text, a file
name in `backticks` links to its code page, "chapter 3" and "lesson 8" link
to their views, and a figure marker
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

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
DOCS = REPO / "docs"
OUT = SITE / "public"
REPO_URL = "https://github.com/mansus-org/leangrad"
FONTS = ("https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:ital,wght@0,400;0,700;1,400"
         "&family=Atkinson+Hyperlegible+Mono:wght@400;700&display=swap")
FIGURE = re.compile(r"^<!-- figure: (\S+) \| (.+?) -->$", re.MULTILINE)
md = MarkdownIt("commonmark").enable("table")


# ---------------------------------------------------------------- the code

# Which files the site shows, and how to highlight them. Generated files
# (models, logs, the built site, the lock file) and docs/ (which become the
# book and course views) are left out.
SKIP_DIRS = {".git", ".lake", ".venv", "venv", "site-packages", "__pycache__", ".pytest_cache", ".direnv", "work",
             "public"}
LANGUAGE = {".lean": "lean4", ".py": "python", ".c": "c", ".h": "c", ".cpp": "cpp", ".comp": "glsl",
            ".glsl": "glsl", ".nix": "nix", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
            ".patch": "diff", ".css": "css", ".js": "js", ".json": "json", ".sh": "bash"}
NAMED = {"Dockerfile": "docker", ".dockerignore": "text", ".gitignore": "text", "lean-toolchain": "text"}

# The order of the code index: the engine first, as the course reads it.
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
    """Chapter and lesson references become links, outside `code`:
    'chapter 10' -> [chapter 10](#ch-10); in 'lessons 10 to 12', each number."""
    def link(m: re.Match) -> str:
        word, numbers = m.group(1), m.group(2)
        anchor = "ch" if word.lower().startswith("chapter") else "lesson"
        if word.lower() in ("chapter", "lesson"):
            return f"[{word} {numbers}](#{anchor}-{numbers})"
        return word + " " + re.sub(r"\d+", lambda n: f"[{n.group()}](#{anchor}-{n.group()})", numbers)

    parts = re.split(r"(`[^`]*`)", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<![\[\w])([Cc]hapters?|[Ll]essons?) (\d+(?:(?:, | and | or | to )\d+)*)\b(?!\])",
                          link, parts[i])
    return "".join(parts)


DOC_TARGETS = {"book.md": "#contents", "README.md": "#course", "verification.md": "#checked"}


def doc_anchor(text: str) -> str | None:
    """The view a reference to docs/ means: the book, the course, a lesson."""
    t = text.strip().removeprefix("docs/") if text.strip().startswith("docs/") else None
    if text.strip() == "book.md":
        t = "book.md"
    if t is None:
        return None
    if t in ("", "README.md"):
        return "#course"
    if t in DOC_TARGETS:
        return DOC_TARGETS[t]
    if m := re.match(r"(\d\d)-[\w-]+\.md$", t):
        return f"#lesson-{int(m.group(1))}"
    return None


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
        if base == "docs" and name in DOC_TARGETS:
            return f'<a href="{DOC_TARGETS[name]}">{label}</a>'
        if lesson := re.match(r"(\d\d)-[\w-]+\.md$", name.rsplit("/", 1)[-1]):
            return f'<a href="#lesson-{int(lesson.group(1))}">{label}</a>'
        if name.rsplit("/", 1)[-1] == "book.md":
            return f'<a href="#contents">{label}</a>'
        target = site.find(name, base)
        if target is None:
            return label
        mention(target)
        return f'<a href="{site.href(target, 0)}">{label}</a>'

    out = re.sub(r'<a href="([^"]*)">(.*?)</a>', rewrite_link, out)

    def link_code(segment: str) -> str:
        def one(m: re.Match) -> str:
            if anchor := doc_anchor(html.unescape(m.group(1))):
                return f'<a href="{anchor}">{m.group(0)}</a>'
            target = site.find(html.unescape(m.group(1)), base)
            if target is None:
                return m.group(0)
            mention(target)
            return f'<a href="{site.href(target, 0)}">{m.group(0)}</a>'
        return re.sub(r"<code>([^<\n]+)</code>", one, segment)

    # Only outside links and code blocks: <pre> blocks and existing <a>s stay as they are.
    pieces = re.split(r"(<pre>.*?</pre>|<a [^>]*>.*?</a>)", out, flags=re.DOTALL)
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
    label: str  # how a mention names it: "chapter 3", "lesson 8"
    part: str
    body: str  # Markdown, without the title line
    number: int = 0


def split_book(book: str) -> tuple[str, list[View], str]:
    """(introduction, chapters, glossary) from docs/book.md."""
    intro_end = book.index("**Contents**")
    intro = book[book.index("\n", book.index("### ")) + 1:intro_end].strip()
    glossary_at = book.index("\n# Glossary")
    chapters, part = [], ""
    for block in re.split(r"\n(?=# Part |## \d+\. )", book[intro_end:glossary_at]):
        heading, _, rest = block.partition("\n")
        if heading.startswith("# Part "):
            part = heading[2:].strip()
        elif m := re.match(r"## (\d+)\. (.+)", heading):
            n = int(m.group(1))
            body = re.sub(r"\n---\s*$", "", rest.strip())
            chapters.append(View(f"ch-{n}", f"{n}. {m.group(2).strip()}", f"chapter {n}", part, body, n))
    return intro, chapters, book[glossary_at:].split("\n", 2)[2].strip()


def lessons() -> list[View]:
    found = []
    for path in sorted(DOCS.glob("[0-9][0-9]-*.md")):
        n = int(path.name[:2])
        heading, _, body = path.read_text().partition("\n")
        title = re.sub(r"^#\s*\d+\.\s*", "", heading).strip()
        found.append(View(f"lesson-{n}", f"{n}. {title}", f"lesson {n}", "The course", body.strip(), n))
    return found


def view_html(v: View, site: Site, prev: View | None, next_: View | None, up: tuple[str, str]) -> str:
    pieces, count, last = [], 0, 0
    for m in FIGURE.finditer(v.body):
        count += 1
        pieces.append(render(v.body[last:m.start()], site, (v.id, v.label)))
        pieces.append(figure(m.group(1), m.group(2), f"Figure {v.number}.{count}", site, (v.id, v.label)))
        last = m.end()
    pieces.append(render(v.body[last:], site, (v.id, v.label)))
    pager = []
    if prev:
        pager.append(f'<a class="prev" href="#{prev.id}"><span>Previous</span> {html.escape(prev.title)}</a>')
    pager.append(f'<a class="up" href="#{up[0]}">{up[1]}</a>')
    if next_:
        pager.append(f'<a class="next" href="#{next_.id}"><span>Next</span> {html.escape(next_.title)}</a>')
    return (f'<section class="view" id="{v.id}" aria-labelledby="{v.id}-title">\n'
            f'<p class="part">{html.escape(v.part)}</p>\n'
            f'<h2 id="{v.id}-title" tabindex="-1">{html.escape(v.title)}</h2>\n' + "".join(pieces) +
            f'<nav class="pager" aria-label="Previous and next">{"".join(pager)}</nav>\n</section>\n')


def simple_view(id_: str, title: str, body_html: str, back: tuple[str, str] = ("contents", "Contents")) -> str:
    return (f'<section class="view" id="{id_}" aria-labelledby="{id_}-title">\n'
            f'<h2 id="{id_}-title" tabindex="-1">{html.escape(title)}</h2>\n{body_html}'
            f'<nav class="pager" aria-label="Back"><a class="up" href="#{back[0]}">{back[1]}</a></nav>\n</section>\n')


def contents_html(intro: str, chapters: list[View], site: Site) -> str:
    out = [render(intro, site, None)]
    part = None
    for ch in chapters:
        if ch.part != part:
            if part is not None:
                out.append("</ol>")
            part = ch.part
            out.append(f'<h3>{html.escape(part)}</h3>\n<ol class="toc" start="{ch.number}">')
        out.append(f'<li><a href="#{ch.id}">{html.escape(ch.title.split(". ", 1)[1])}</a></li>')
    out.append("</ol>")
    out.append('<h3>Also on this site</h3>\n<ul class="toc">'
               '<li><a href="#course">The course</a>: 14 lessons, each naming the files to read, the commands '
               'to run, and exercises</li>'
               '<li><a href="#code">The code</a>: every source file, with links to where the text explains it</li>'
               '<li><a href="#glossary">Glossary</a></li>'
               '<li><a href="#checked">How this book was checked</a></li></ul>')
    return ('<section class="view" id="contents" aria-labelledby="contents-title">\n'
            '<h2 id="contents-title" tabindex="-1">Contents</h2>\n' + "\n".join(out) + "\n</section>\n")


def glossary_html(glossary: str) -> str:
    entries = re.findall(r"^- \*\*(.+?)\*\*: (.+?)(?=\n- \*\*|\Z)", glossary, re.MULTILINE | re.DOTALL)
    items = "\n".join(f"<dt>{md.renderInline(term)}</dt><dd>{md.renderInline(' '.join(text.split()))}</dd>"
                      for term, text in entries)
    return simple_view("glossary", "Glossary", f'<dl class="glossary">\n{items}\n</dl>\n')


def code_index_html(site: Site) -> str:
    """The code view: each directory in reading order, its README (if any)
    rendered, then its files with their sizes."""
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in site.files:
        by_dir[f.rsplit("/", 1)[0] if "/" in f else ""].append(f)
    order = [d for d in DIRECTORY_ORDER if d in by_dir] + sorted(d for d in by_dir if d not in DIRECTORY_ORDER)
    out = ['<p>Every source file of the repository, as of this build. Each page has line numbers and '
           'lists the chapters and lessons that explain the file. To run the code, clone '
           f'<a href="{REPO_URL}">{REPO_URL.removeprefix("https://")}</a>; the course says what to run.</p>',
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

def header(depth: int) -> str:
    home = "../" * depth + "index.html" if depth else ""
    return f"""<a class="skip" href="#main">Skip to the text</a>
<header class="site">
<div class="bar">
<p class="title"><a href="{home}#contents">The LeanGrad Book</a></p>
<nav aria-label="Site">
<a href="{home}#contents">Book</a>
<a href="{home}#course">Course</a>
<a href="{home}#code">Code</a>
<a href="{home}#glossary">Glossary</a>
<button type="button" id="theme">Theme: system</button>
</nav>
</div>
<p class="tagline">Machine learning and GPU computing, from first principles.</p>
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
</head>
<body>
{header(depth)}{body}<footer class="site">
<p>The LeanGrad book, its course, and every source file of the repository, generated from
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
        def order(item: tuple[str, str]) -> tuple[bool, int]:  # chapters, then lessons, in order
            kind, num = item[0].rsplit("-", 1)
            return (kind != "ch", int(num))
        links = ", ".join(f'<a href="{up}index.html#{vid}">{html.escape(label)}</a>'
                          for vid, label in sorted(explained.items(), key=order))
        refs = f'<p class="refs">Explained in {links}.</p>'
    crumbs = [f'<a href="{up}index.html#code">Code</a>']
    if directory:
        parts = directory.split("/")
        crumbs += [f'<a href="{site.href("/".join(parts[:i + 1]), depth)}">{html.escape(p)}</a>'
                   for i, p in enumerate(parts)]
    body = (f'<main id="main" tabindex="-1" class="code-page">\n<p class="part">{" / ".join(crumbs)}</p>\n'
            f'<h1 class="file">{html.escape(name)}</h1>\n'
            f'<p class="meta">{text.count(chr(10)):,} lines · <a href="{REPO_URL}/blob/main/{path}">on GitHub</a></p>\n'
            f'{refs}\n{content}\n</main>\n')
    return document(f"{path} · The LeanGrad Book", body, depth)


def main() -> int:
    site = Site(sources())
    intro, chapters, glossary = split_book((DOCS / "book.md").read_text())
    course = lessons()
    views = [contents_html(intro, chapters, site)]
    for i, ch in enumerate(chapters):
        views.append(view_html(ch, site, chapters[i - 1] if i else None,
                               chapters[i + 1] if i + 1 < len(chapters) else None, ("contents", "Contents")))
    views.append(glossary_html(glossary))
    course_intro = re.sub(r"\A# .*\n", "", (DOCS / "README.md").read_text())
    views.append(simple_view("course", "The course", render(course_intro, site, None)))
    for i, lesson in enumerate(course):
        views.append(view_html(lesson, site, course[i - 1] if i else None,
                               course[i + 1] if i + 1 < len(course) else None, ("course", "Course")))
    checked = re.sub(r"\A# .*\n", "", (DOCS / "verification.md").read_text())
    views.append(simple_view("checked", "How this book was checked", render(checked, site, None)))
    views.append(code_index_html(site))

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code").mkdir(parents=True)
    shutil.copy(SITE / "style.css", OUT / "style.css")
    shutil.copy(SITE / "app.js", OUT / "app.js")
    main_html = ('<main id="main" tabindex="-1">\n<p class="missing" id="missing" hidden>'
                 'There is no page at that address. Here are the contents.</p>\n' + "".join(views) + "</main>\n")
    (OUT / "index.html").write_text(document("The LeanGrad Book", main_html, 0))
    # The server's page for an unknown address (Dockerfile: E404 in httpd.conf).
    # Its links are absolute, because it answers at any depth.
    missing = document("Not found · The LeanGrad Book",
                       '<main id="main" tabindex="-1">\n<h1 class="file">No page here</h1>\n'
                       '<p>There is no page at this address. The book starts at the '
                       '<a href="/index.html#contents">contents</a>; every source file is listed in '
                       '<a href="/index.html#code">the code</a>.</p>\n</main>\n', 0)
    missing = missing.replace('href="style.css"', 'href="/style.css"').replace('src="app.js"', 'src="/app.js"')
    missing = missing.replace('href="#', 'href="/index.html#').replace('href="/index.html#main"', 'href="#main"')
    (OUT / "404.html").write_text(missing)
    for path in site.files:
        target = OUT / page_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code_page(path, site))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    figures = sum(len(FIGURE.findall(c.body)) for c in chapters)
    print(f"site/public: {len(chapters)} chapters, {len(course)} lessons, {figures} figures, "
          f"{len(site.files)} code pages, {size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
