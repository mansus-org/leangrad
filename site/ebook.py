"""The book as one PDF and one EPUB, from the same Markdown as the website.

site/build.py calls `write` and puts both next to index.html:

  leangrad.pdf    A4, set by WeasyPrint, with page numbers in the contents and
                  in the running foot, and bookmarks
  leangrad.epub   EPUB 3: a zip of one XHTML file per chapter

Both hold the contents, the chapters, the answers, the glossary and how the
book was checked. Links between chapters stay inside the book; links to source
files go to the website. Book readers know neither the site's stylesheet nor
CSS variables, so every drawing carries its own resolved styles, and both
files embed the fonts in site/fonts/ (Atkinson Hyperlegible, and DejaVu for
the mathematical signs that it lacks).
"""

from __future__ import annotations

import html
import io
import re
import tomllib
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

SITE = Path(__file__).resolve().parent
SITE_URL = "https://leangrad.mansus.org"
_BOOK = tomllib.loads((SITE / "text.toml").read_text())["book"]  # the strings around the text: site/text.toml
TITLE, SUBTITLE, AUTHOR = _BOOK["title"], _BOOK["subtitle"], _BOOK["author"]
BOOK_ID = "https://leangrad.mansus.org/leangrad.epub"

# (CSS family, weight, style, file, where to pin the variable font's axes)
FONTS = [
    ("Book", 400, "normal", "AtkinsonHyperlegibleNext.ttf", {"wght": 400}),
    ("Book", 600, "normal", "AtkinsonHyperlegibleNext.ttf", {"wght": 600}),
    ("Book", 700, "normal", "AtkinsonHyperlegibleNext.ttf", {"wght": 700}),
    ("Book", 400, "italic", "AtkinsonHyperlegibleNext-Italic.ttf", {"wght": 400}),
    ("Code", 400, "normal", "AtkinsonHyperlegibleMono.ttf", {"wght": 400}),
    ("Code", 500, "normal", "AtkinsonHyperlegibleMono.ttf", {"wght": 500}),  # inline code in the text
    ("Code", 700, "normal", "AtkinsonHyperlegibleMono.ttf", {"wght": 700}),
    ("Code", 400, "italic", "AtkinsonHyperlegibleMono-Italic.ttf", {"wght": 400}),
    ("Signs", 400, "normal", "DejaVuSans.ttf", None),
    ("CodeSigns", 400, "normal", "DejaVuSansMono.ttf", None),
]


@dataclass
class Section:
    """One chapter, or one of the texts around them."""
    id: str
    title: str
    body: str  # HTML, as the website shows it
    part: str = ""


# ---------------------------------------------------------------- shared

def fonts(text: str) -> dict[str, bytes]:
    """The font files by name, cut down to the characters of the book."""
    found = {}
    for family, weight, style, file, axis in FONTS:
        font = TTFont(SITE / "fonts" / file)
        if axis:
            font = instancer.instantiateVariableFont(font, axis)
        cutter = subset.Subsetter(subset.Options(notdef_outline=True))
        cutter.populate(text=text)
        cutter.subset(font)
        out = io.BytesIO()
        font.save(out)
        found[f"{family}-{weight}-{style}.ttf"] = out.getvalue()
    return found


def missing_signs(text: str) -> set[str]:
    """Characters that no embedded font can draw."""
    known = {c for _, _, _, file, _ in FONTS for c in TTFont(SITE / "fonts" / file).getBestCmap()}
    return {c for c in text if c.isprintable() and ord(c) not in known}


def font_faces(folder: str) -> str:
    return "\n".join(f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: {style}; '
                     f'src: url("{folder}{family}-{weight}-{style}.ttf"); }}' for family, weight, style, _, _ in FONTS)


def drawing_styles() -> str:
    """The `.fig` rules of style.css for use inside an SVG: without the prefix,
    and with the light theme's values in place of the variables, on white
    paper like the pages."""
    css = (SITE / "style.css").read_text()
    values = dict(re.findall(r"--([\w-]+): ([^;]+);", css[css.index(":root {"):css.index("}")]))
    values |= {"paper": "#ffffff", "text": "Book, Signs, sans-serif", "mono": "Code, CodeSigns, monospace"}
    rules = re.findall(r"^\.fig ((?:text|\.)[^{]*\{[^}]*\})$", css, re.MULTILINE)
    return re.sub(r"var\(--([\w-]+)\)", lambda m: values[m.group(1)], "\n".join(rules))


def adapt(body: str, styles: str, link) -> str:
    """A website section for a book: drawings with their own styles, no
    scrolling boxes, and every address through `link`."""
    body = re.sub(r"(<svg [^>]*>)", lambda m: f"{m.group(1)}<style>{styles}</style>", body)
    body = re.sub(r'<div class="scroll"[^>]*>', '<div class="wide">', body)
    return re.sub(r'(<a [^>]*?)href="([^"]*)"', lambda m: f'{m.group(1)}href="{link(m.group(2))}"', body)


def outside(url: str) -> str:
    """The full address of a link that leaves the book."""
    return url if re.match(r"[a-z]+:", url) else f"{SITE_URL}/{url if not url.startswith('#') else 'index.html' + url}"


def ids(section: Section) -> set[str]:
    return {section.id, *re.findall(r' id="([^"]+)"', section.body)}


def heading(s: Section) -> str:
    """A section's title. A chapter's number stands apart, as on the website;
    the running foot and the bookmarks read the whole title."""
    number, dot, name = s.title.partition(". ")
    title = html.escape(s.title)
    if dot and number.isdigit():
        return f'<h1 data-running="{title}"><span class="num">{number}</span> {html.escape(name)}</h1>'
    return f'<h1 data-running="{title}">{title}</h1>'


def cover(sign: str) -> str:
    return (f'<section class="cover"><div class="sign">{sign}</div><h1>{TITLE}</h1><p class="lede">{SUBTITLE}</p>'
            f'<p class="where"><a href="{SITE_URL}">{SITE_URL.removeprefix("https://")}</a></p></section>')


# ---------------------------------------------------------------- PDF

def pdf(sections: list[Section], files: dict[str, bytes], sign: str, target: Path) -> int:
    from weasyprint import HTML
    from weasyprint.urls import URLFetcher, URLFetcherResponse

    class Fetcher(URLFetcher):
        """Fonts come from memory. Nothing is read from the network."""

        def fetch(self, url, headers=None):
            return URLFetcherResponse(url, files[url.removeprefix("font:")], {"Content-Type": "font/ttf"})

    inside = set().union(*map(ids, sections))
    styles = drawing_styles()

    def link(url: str) -> str:
        return url if url.startswith("#") and url[1:] in inside else outside(url)

    toc, body, part = [], [], None
    for s in sections:
        if s.part and s.part != part:
            toc.append(f"<h3>{html.escape(s.part)}</h3>")
        part = s.part or part
        toc.append(f'<p><a href="#{s.id}">{html.escape(s.title)}</a></p>')
        part_label = f'<p class="part">{html.escape(s.part)}</p>' if s.part else ""
        body.append(f'<section class="chapter" id="{s.id}">{part_label}{heading(s)}\n'
                    f'{adapt(s.body, styles, link)}</section>')
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title>'
            f'<meta name="author" content="{AUTHOR}"><meta name="description" content="{SUBTITLE}">'
            f'<style>{font_faces("font:")}\n{(SITE / "book.css").read_text()}\n{(SITE / "print.css").read_text()}</style>'
            f'</head><body>{cover(sign)}'
            f'<nav class="toc"><h1>Contents</h1>{"".join(toc)}</nav>{"".join(body)}</body></html>')
    document = HTML(string=page, url_fetcher=Fetcher()).render()
    document.write_pdf(target)
    return len(document.pages)


# ---------------------------------------------------------------- EPUB

class Xhtml(HTMLParser):
    """HTML to well-formed XHTML: closed empty elements, escaped text, no
    named entities. Enough for what markdown-it, Pygments and our SVGs emit."""
    VOID = {"br", "hr", "img", "meta", "link", "input", "col", "wbr"}
    # HTMLParser lowercases names, and SVG's are case-sensitive.
    CASE = {n.lower(): n for n in ("viewBox", "preserveAspectRatio", "markerWidth", "markerHeight", "refX", "refY",
                                   "textLength", "lengthAdjust", "gradientUnits", "gradientTransform",
                                   "patternUnits", "clipPath", "linearGradient", "radialGradient", "markerUnits")}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []

    def tag(self, name: str, attrs, end: str) -> None:
        text = "".join(f' {self.CASE.get(k, k)}="{html.escape(v if v is not None else k)}"' for k, v in attrs)
        self.out.append(f"<{self.CASE.get(name, name)}{text}{end}>")

    def handle_starttag(self, tag, attrs):
        self.tag(tag, attrs, "/" if tag in self.VOID else "")

    def handle_startendtag(self, tag, attrs):
        self.tag(tag, attrs, "/")

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            self.out.append(f"</{self.CASE.get(tag, tag)}>")

    def handle_data(self, data):
        self.out.append(html.escape(data, quote=False))


def xhtml(text: str) -> str:
    parser = Xhtml()
    parser.feed(text)
    parser.close()
    return "".join(parser.out)


def epub_page(title: str, body: str, svg: bool = False) -> str:
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en" '
            f'xml:lang="en">\n<head><title>{html.escape(title)}</title>'
            f'<link rel="stylesheet" type="text/css" href="book.css"/></head>\n<body>\n{body}\n</body>\n</html>\n')


def epub(sections: list[Section], files: dict[str, bytes], sign: str, target: Path) -> None:
    where = {i: s.id for s in sections for i in ids(s)}
    styles = drawing_styles()

    def link(url: str) -> str:
        if url.startswith("#") and url[1:] in where:
            page = where[url[1:]]
            return f"{page}.xhtml" + ("" if url[1:] == page else url)
        return outside(url)

    pages = {}
    for s in sections:
        part = f'<p class="part">{html.escape(s.part)}</p>' if s.part else ""
        body = xhtml(f"{part}{heading(s)}\n{adapt(s.body, styles, link)}")
        pages[s.id] = epub_page(s.title, f'<section id="{s.id}">{body}</section>')

    toc, part = [], None
    for s in sections:
        if s.part != part:
            toc.append("</ol></li>" if part else "")
            toc.append(f"<li><span>{html.escape(s.part)}</span><ol>" if s.part else "")
            part = s.part
        toc.append(f'<li><a href="{s.id}.xhtml">{html.escape(s.title)}</a></li>')
    toc.append("</ol></li>" if part else "")
    nav = epub_page("Contents", f'<nav epub:type="toc"><h1>Contents</h1><ol>{"".join(toc)}</ol></nav>')
    front = epub_page(TITLE, xhtml(cover(sign)))

    def item(id_: str, href: str, kind: str, properties: str = "") -> str:
        extra = f' properties="{properties}"' if properties else ""
        return f'<item id="{id_}" href="{href}" media-type="{kind}"{extra}/>'

    page_type = "application/xhtml+xml"
    manifest = [item("nav", "nav.xhtml", page_type, "nav"), item("cover", "cover.xhtml", page_type, "svg"),
                item("css", "book.css", "text/css"),
                *(item(s.id, f"{s.id}.xhtml", page_type, "svg" if "<svg" in pages[s.id] else "") for s in sections),
                *(item(f"font{i}", f"fonts/{name}", "font/ttf") for i, name in enumerate(files))]
    spine = "".join(f'<itemref idref="{i}"/>' for i in ["cover", "nav", *(s.id for s in sections)])
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    package = (f'<?xml version="1.0" encoding="utf-8"?>\n<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
               f'unique-identifier="id" xml:lang="en">\n<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
               f'<dc:identifier id="id">{BOOK_ID}</dc:identifier><dc:title>{TITLE}</dc:title>'
               f'<dc:language>en</dc:language><dc:creator>{AUTHOR}</dc:creator>'
               f'<dc:description>{SUBTITLE}</dc:description>'
               f'<meta property="dcterms:modified">{modified}</meta></metadata>\n'
               f'<manifest>{"".join(manifest)}</manifest>\n<spine>{spine}</spine>\n</package>\n')
    container = ('<?xml version="1.0"?>\n<container version="1.0" '
                 'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                 '<rootfile full-path="book/package.opf" media-type="application/oebps-package+xml"/>'
                 '</rootfiles></container>\n')
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        # The format wants this file first and uncompressed, so readers can recognise an EPUB by its first bytes.
        z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", container)
        z.writestr("book/package.opf", package)
        z.writestr("book/book.css", font_faces("fonts/") + "\n" + (SITE / "book.css").read_text())
        z.writestr("book/nav.xhtml", nav)
        z.writestr("book/cover.xhtml", front)
        for name, page in pages.items():
            z.writestr(f"book/{name}.xhtml", page)
        for name, data in files.items():
            z.writestr(f"book/fonts/{name}", data)


def write(sections: list[Section], out: Path, sign: str) -> str:
    """Write both files to `out`; a line about them for the build's output."""
    text = html.unescape(re.sub(r"<[^>]+>", "", "".join(s.title + s.part + s.body for s in sections)))
    text += TITLE + SUBTITLE + SITE_URL + "Contents 0123456789•◦▪"  # and what the styles add
    if unknown := missing_signs(text):
        raise SystemExit(f"no font in site/fonts/ draws {' '.join(sorted(unknown))}: the PDF would show boxes")
    files = fonts(text)
    pages = pdf(sections, files, sign, out / "leangrad.pdf")
    epub(sections, files, sign, out / "leangrad.epub")
    sizes = [(out / name).stat().st_size / 1024 for name in ("leangrad.pdf", "leangrad.epub")]
    return f"leangrad.pdf: {pages} pages, {sizes[0]:.0f} KB; leangrad.epub: {sizes[1]:.0f} KB"
