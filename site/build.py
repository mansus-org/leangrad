"""Build the book's website from docs/book.md.

    cd python && uv run --group site ../site/build.py

Writes site/index.html: the whole book as one page, with nothing to fetch but
the fonts. Open it in any browser; the Dockerfile at the repository's root
serves it at https://leangrad.mansus.org.

How it works:
  1. The book is split at its headings: "# Part ..." starts a part,
     "## N. Title" a chapter, "# Glossary" the glossary.
  2. Each chapter's Markdown becomes HTML (markdown-it-py, CommonMark plus
     tables). "chapter N" in the text becomes a link to that chapter.
  3. Figure markers in the book, lines like
         <!-- figure: tape | The perceptron's tape, forward and backward -->
     become the SVG drawing site/figures/tape.svg with a numbered caption.
     (On GitHub the markers are invisible HTML comments.)
  4. All chapters go into one page. CSS shows only the one whose id matches
     the address's #fragment (#ch-3), or the contents when none does, so the
     site reads without JavaScript; site/app.js adds the theme switch.

The look is specified in site/DESIGN.md; the styles are site/style.css.
"""

from __future__ import annotations

import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt

SITE = Path(__file__).resolve().parent
BOOK = SITE.parent / "docs" / "book.md"
FIGURE = re.compile(r"^<!-- figure: (\S+) \| (.+?) -->$", re.MULTILINE)
md = MarkdownIt("commonmark").enable("table")


@dataclass
class Chapter:
    number: int
    title: str
    part: str
    body: str  # Markdown, without the title line
    figures: list[str] = field(default_factory=list)  # names used, in order

    @property
    def id(self) -> str:
        return f"ch-{self.number}"


def split(book: str) -> tuple[str, list[Chapter], str]:
    """(introduction, chapters, glossary) from the book's Markdown."""
    intro_end = book.index("**Contents**")
    intro = book[book.index("\n", book.index("### ")) + 1:intro_end].strip()
    glossary_at = book.index("\n# Glossary")
    chapters: list[Chapter] = []
    part = ""
    for block in re.split(r"\n(?=# Part |## \d+\. )", book[intro_end:glossary_at]):
        heading, _, rest = block.partition("\n")
        if heading.startswith("# Part "):
            part = heading[2:].strip()
        elif m := re.match(r"## (\d+)\. (.+)", heading):
            body = re.sub(r"\n---\s*$", "", rest.strip())
            chapters.append(Chapter(int(m.group(1)), m.group(2).strip(), part, body))
    return intro, chapters, book[glossary_at:].split("\n", 2)[2].strip()


def link_chapters(text: str) -> str:
    """Chapter references become Markdown links, outside `code` spans:
    'chapter 10' -> '[chapter 10](#ch-10)', and in 'chapters 11 and 12'
    each number links to its chapter."""
    def link(m: re.Match) -> str:
        word, numbers = m.group(1), m.group(2)
        if word.lower() == "chapter":
            return f"[{word} {numbers}](#ch-{numbers})"
        return word + " " + re.sub(r"\d+", lambda n: f"[{n.group()}](#ch-{n.group()})", numbers)

    parts = re.split(r"(`[^`]*`)", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\b([Cc]hapters?) (\d+(?:(?:, | and | or )\d+)*)\b", link, parts[i])
    return "".join(parts)


def render(markdown: str) -> str:
    """Markdown to HTML, adapted to the site: tables scroll in their own box,
    and links to repository files (which the site can't serve) become text."""
    out = md.render(markdown)
    out = out.replace("<table>", '<div class="scroll" role="region" aria-label="Table"><table>')
    out = out.replace("</table>", "</table></div>")
    out = re.sub(r'<a href="(?!https?:|#)[^"]*">(.*?)</a>', r"\1", out)
    return out


def figure(name: str, caption: str, label: str) -> str:
    """An SVG drawing with its caption. The drawing scales down to the column
    but never above its own size, and scrolls sideways on narrow screens."""
    svg = (SITE / "figures" / f"{name}.svg").read_text().strip()
    width = re.search(r'<svg[^>]* width="(\d+)"', svg).group(1)
    svg = svg.replace("<svg ", f'<svg style="max-width: {width}px" ', 1)
    return (f'<figure class="fig">\n<div class="scroll" role="region" aria-label="{label}">{svg}</div>\n'
            f'<figcaption><span class="fig-label">{label}</span> {md.renderInline(link_chapters(caption))}</figcaption>\n'
            '</figure>\n')


def chapter_html(ch: Chapter, prev: Chapter | None, next_: Chapter | None) -> str:
    pieces, count, last = [], 0, 0
    text = ch.body
    for m in FIGURE.finditer(text):
        count += 1
        pieces.append(render(link_chapters(text[last:m.start()])))
        pieces.append(figure(m.group(1), m.group(2), f"Figure {ch.number}.{count}"))
        ch.figures.append(m.group(1))
        last = m.end()
    pieces.append(render(link_chapters(text[last:])))
    pager = []
    if prev:
        pager.append(f'<a class="prev" href="#{prev.id}"><span>Previous</span> {prev.number}. {html.escape(prev.title)}</a>')
    pager.append('<a class="up" href="#contents">Contents</a>')
    if next_:
        pager.append(f'<a class="next" href="#{next_.id}"><span>Next</span> {next_.number}. {html.escape(next_.title)}</a>')
    return (f'<section class="view chapter" id="{ch.id}" aria-labelledby="{ch.id}-title">\n'
            f'<p class="part">{html.escape(ch.part)}</p>\n'
            f'<h2 id="{ch.id}-title" tabindex="-1">{ch.number}. {html.escape(ch.title)}</h2>\n'
            + "".join(pieces) +
            f'<nav class="pager" aria-label="Chapter navigation">{"".join(pager)}</nav>\n</section>\n')


def contents_html(intro: str, chapters: list[Chapter]) -> str:
    out = ['<section class="view" id="contents" aria-labelledby="contents-title">',
           '<h2 id="contents-title" tabindex="-1">Contents</h2>', render(link_chapters(intro))]
    part = None
    for ch in chapters:
        if ch.part != part:
            if part is not None:
                out.append("</ol>")
            part = ch.part
            out.append(f'<h3>{html.escape(part)}</h3>\n<ol class="toc" start="{ch.number}">')
        out.append(f'<li><a href="#{ch.id}">{html.escape(ch.title)}</a></li>')
    out.append("</ol>")
    out.append('<h3>Reference</h3>\n<ul class="toc"><li><a href="#glossary">Glossary</a></li></ul>')
    out.append("</section>")
    return "\n".join(out)


def glossary_html(glossary: str) -> str:
    """The book's glossary list ("- **Term**: definition") as a definition list."""
    entries = re.findall(r"^- \*\*(.+?)\*\*: (.+?)(?=\n- \*\*|\Z)", glossary, re.MULTILINE | re.DOTALL)
    items = "\n".join(f"<dt>{md.renderInline(term)}</dt><dd>{md.renderInline(' '.join(text.split()))}</dd>"
                      for term, text in entries)
    return (f'<section class="view" id="glossary" aria-labelledby="glossary-title">\n'
            f'<h2 id="glossary-title" tabindex="-1">Glossary</h2>\n<dl class="glossary">\n{items}\n</dl>\n'
            f'<nav class="pager" aria-label="Chapter navigation"><a class="up" href="#contents">Contents</a></nav>\n'
            f'</section>\n')


def page() -> tuple[str, str, list[Chapter]]:
    intro, chapters, glossary = split(BOOK.read_text())
    views = [contents_html(intro, chapters)]
    for i, ch in enumerate(chapters):
        views.append(chapter_html(ch, chapters[i - 1] if i else None,
                                  chapters[i + 1] if i + 1 < len(chapters) else None))
    views.append(glossary_html(glossary))
    style = (SITE / "style.css").read_text()
    script = (SITE / "app.js").read_text()
    fonts = ("https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:ital,wght@0,400;0,700;1,400"
             "&family=Atkinson+Hyperlegible+Mono:wght@400;700&display=swap")
    head = f"""<title>The LeanGrad Book</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{fonts}">
<style>
{style}</style>
"""
    body = f"""<a class="skip" href="#main">Skip to the text</a>
<header class="site">
<div class="bar">
<h1><a href="#contents">The LeanGrad Book</a></h1>
<nav aria-label="Book">
<a href="#contents">Contents</a>
<a href="#glossary">Glossary</a>
<button type="button" id="theme">Theme: system</button>
</nav>
</div>
<p class="tagline">Machine learning and GPU computing, from first principles.</p>
</header>
<main id="main" tabindex="-1">
<p class="missing" id="missing" hidden>There is no page at that address. Here are the contents.</p>
{"".join(views)}</main>
<footer class="site">
<p>Generated from <code>docs/book.md</code> in the LeanGrad repository. Every measurement was made
on the machine the book describes (a Radeon 8060S); the course in <code>docs/README.md</code> says how
to reproduce each one.</p>
</footer>
<script>
{script}</script>
"""
    return head, body, chapters


def main() -> int:
    head, body, chapters = page()
    (SITE / "index.html").write_text(
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head + '</head>\n<body>\n' + body + "</body>\n</html>\n")
    figures = sum(len(c.figures) for c in chapters)
    print(f"site/index.html: {len(chapters)} chapters, {figures} figures, "
          f"{len(head + body) / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
