# DESIGN.md: The LeanGrad Book website

Direction chosen by the project owner: **a calm textbook in the Mansus
language.** The reading stays what it was (one column of text, simple static
diagrams, no motion beyond hover states, fast to read on a phone); the look
is the one the other mansus-org sites share, (R)Evolution
(`mansus-org/revolution`) and myself (`mansus-org/myself`): 1-bit e-ink, two
inks, Atkinson Hyperlegible for everything people read. The others set their
titles and wordmarks in Anybody; this book uses Atkinson for those too (see
Typography).

Dial: ENERGY 2 / RHYTHM 1 / MOTION 1

Design Read: a calm technical textbook for junior developers learning machine
learning and GPU computing from first principles, in the Mansus group's 1-bit
e-ink language, dial ENERGY 2 / RHYTHM 1 / MOTION 1.

## Identity

- **What it is:** the main document of the project: the book and every
  source file, generated from `docs/` and the code (`site/build.py`),
  so the site never disagrees with either.
- **Personality:** patient, exact and personal: one author talking, with
  asides and a dry sense of humour. It explains; it never sells.
- **The sign:** a nabla, ∇, the gradient, drawn cell by cell like the other
  Mansus bitmaps (revolution's R, myself's m), over the dithered ghost of the
  delta, Δ, it was before it turned around. Forward difference, read
  backwards, is the gradient: the whole of Part I in one letter. It stands on
  the contents and on the cover of the PDF and the EPUB; the favicon is the
  nabla alone. `sign()` in `build.py` draws it, at build time, so it needs no
  script.
- **Identity motif:** the book's visual grammar for computation. In every
  diagram about a computation, the forward direction is drawn in solid ink
  and the backward direction (gradients) pixel-dotted, and nothing else is
  dotted that way. It recurs in chapters 2, 5, 26 and 27 (gradient descent,
  the tape, distillation and GRPO).

## Palette: two inks

| token | light | dark | used for |
|---|---|---|---|
| `--paper` | #E4E2DB | #141414 | background, the fill of boxes in figures |
| `--ink` | #141414 | #E4E2DB | everything else: text, rules, frames, figures |

14.2:1, ink on paper, in both themes. There is no other colour and no flat
grey, no transparency, no rounded corner and no blur. Grey is only ever
dither, made of real 2 px squares: `--sparse` (one square in four) for pixel
rules and leaders, and patterns of 25, 50 and 75 % inside the figures.
The dark theme swaps the two inks, as myself's notes leave possible; the
theme button cycles system, light and dark.

Where the old palette carried meaning, weight and texture carry it now:
links are underlined ink, secondary text is smaller rather than greyer, the
data a figure is about is solid or heavy and the rest hollow, thin or
dithered.

## Typography

- **Atkinson Hyperlegible Next, weight 600** for titles: the book's title,
  chapter titles, section heads, part names. They lead by size and by the
  rules above them, not by weight. Until December 2026 titles were Anybody at
  width 50, weight 900, as on revolution and myself; in a textbook with
  hundreds of headings that black condensed was too loud.
- **Atkinson Hyperlegible Next** for the wordmark and the numbers set large
  too: the wordmark `leangrad` at weight 700, chapter numbers (on a chapter's
  head, set large like revolution's issue numbers, and in the contents) at
  600 with tabular figures. Until December 2026 both were Anybody, the cut
  revolution and myself use (width 150, weight 860 for the wordmark; width
  50, weight 700 for the numbers); beside Atkinson titles they looked like
  another book's. Anybody is no longer used.
- **Atkinson Hyperlegible Next** for everything people read: text, captions,
  tables, navigation, buttons, stamps. The Braille Institute designed it so
  that similar letters stay distinct for low-vision readers, which serves
  "maximum readability" directly.
- **Atkinson Hyperlegible Mono** for code and tape notation. It is from the
  same family, so code sits in the text without a jarring change, and it
  distinguishes 0/O and 1/l/I. Inline code has no box: the face is the
  difference.
- Scale: body 1.125rem with 1.6 line height, weight 420; section heads
  1.75 to 2.25rem; chapter titles up to 3.5rem with the number up to 7.5rem;
  small 0.9375rem. Measure about 65 characters. The text is justified, on the
  website, in the PDF and in the EPUB, with automatic hyphens (and a balanced
  last line on the website) so a line with long inline code doesn't open gaps.

The website loads both families from Google Fonts, as revolution does.
The PDF and the EPUB embed them from `fonts/` (Atkinson pinned at weights 400,
600 and 700), and DejaVu Sans for mathematical signs Atkinson lacks.

## Layout

- The top: no bar. The sign and the wordmark open every page, and scroll
  away with it. A square **Menu** button (2 px border) stays in the top right
  corner; it opens a panel from the right, edged by a 2 px rule, with the
  views (Book, Code, Glossary, Answers, Checking this book), every chapter by
  part with its number (the one shown in ink), and the theme as three buttons (System,
  Light, Dark). It is a `<details>`, so it opens without script; with
  script, Esc, a click outside it, or a link followed closes it. Until
  December 2026 a bar held the wordmark, the sections and a "Theme:" button,
  over a 1 px rule; reading wanted the space more than the bar's links.
- One column, about 42rem wide, with 16px gutters on phones. Rhythm 1: every
  chapter has the same structure, on purpose, because a textbook should be
  predictable.
- A chapter opens with its part as a stamp (an ink label), its title, and its
  number set large at the right like revolution's issue numbers, closed by a
  pixel rule. Section heads hang under a 3 px rule, as in revolution's
  articles.
- The contents: the title, one line, the actions (chapter 1, PDF, EPUB) and
  the sign; then each part under a 3 px rule, its chapters as strips, title
  running into a pixel leader and the number at the right.
- Views: Contents (the default), one chapter at a time (`#ch-1` to
  `#ch-35`), Glossary, the code index, and how the book was checked. Chapters
  end with previous/next links under a 3 px rule.
- Code pages: one per source file, wider (64rem), since code lines are; the
  file name in the code font, a breadcrumb back to the code index, and the
  views that explain the file. The source scrolls sideways in its own frame.
- Wide tables and diagrams scroll inside their own containers; the page never
  scrolls sideways.

## Components

- **Stamp:** 14 px weight 700, paper on ink. The part of a chapter, "Previous"
  and "Next", a part's number on the contents.
- **Button:** a 2 px ink frame, 44 px tall, weight 700; hover inverts it. The
  primary one is inverted from the start.
- **Frame:** 1 px ink around code blocks, figures and source files. A code
  block that names its language (Python, Lean, GLSL…) carries the name as a
  label inside the frame.
- **Rules:** 1 px solid under the chrome and above the footer, 3 px above
  section heads and parts, pixel-dotted (`--sparse`) between glossary entries
  and file lists, above captions and under a chapter's opening; 1 px dotted
  between rows of tables.
- **Bullets** are single square pixels; nested ones are hollow.

## Figures

- Drawn as SVG by `figures/make.py` (data) and `figures/diagrams.py`
  (concepts), inlined into the page, and coloured through CSS classes so they
  follow the theme. Framed, with the caption under a pixel rule.
- Two inks there too: `box` (2 px ink, an operation or a step), `soft` (1 px
  ink, data at rest), `outline` (dotted, a part of a whole); `heavy` for the
  line a figure is about, `hollow` for "the others" next to solid ink; tones
  as per-figure `<pattern>`s of 2 px squares.
- Text inside figures is 13 to 15 px at natural size. A figure never scales
  above its natural size, and never below 34rem wide (30rem on screens under
  40rem): past that it scrolls sideways in its own box instead of shrinking
  its text further.

## Code

- Highlighted at build time (Pygments), so pages need no script to read.
- Syntax is two faces, weight and slant, nothing new. The code is in the
  mono; its comments are in the text face, in italic, so they read as the book
  talking beside the code. A comment that lines things up with its own spaces
  (two or more inside it) stays in the mono, and so do docstrings, which
  often hold aligned tables. Keywords and the names a line defines are bold,
  strings and docstrings italic. A shell session (a block starting with
  `$ `) is highlighted too: the command bold, its output as it is.
- Inline code in the text is a shade heavier than the text (500).
- Line numbers are light, unselectable, behind a pixel rule, and link to
  their line (`#L-42`).

## Running code

- A block the page can run has a bar under it: Run (reversed out of ink, the
  one filled button), Edit, Reset, and the file it is saved as, in the mono.
  Its output is a box under the bar, with a 6 px rule on the left; errors are
  italic, and only the reader's own lines are in a traceback.
- An exercise is framed in 3 px of ink, its code ready to type into; Check
  lists each check with ✓ or ✗ and, under a failure, what pytest said. The
  checks fold away under a button; the answer appears only when asked for,
  in a dashed box.
- Nothing new: the site's buttons, its two inks, no colour.

## The PDF and the EPUB

A lighter hand, because readers restyle them and paper wants white: ink on
white pages, Atkinson semibold for titles (a chapter's number large above its
title),
the part in an outlined label, section heads under a 2 px rule, code and
figures in 1 px frames, tables with dotted rows, links underlined in dots.
The PDF's cover is the one page on paper colour, with the sign. Nothing in
either changes the size or face of the running text.

## Motion

None beyond colour changes on hover and focus (MOTION 1). No e-ink flash, no
painting in: the sign is drawn once, still. There is nothing to pause, and
`prefers-reduced-motion` has nothing to remove.

## Content rules

- Every number shown was measured in this repository on the machine described
  in the book (Radeon 8060S). Unmeasured values are not shown.
- No logo beyond the sign, no people, no testimonials. The product name is
  set as text.
- File names in the text link to their code pages; the site holds every
  source file, so the reader never needs the repository open.
