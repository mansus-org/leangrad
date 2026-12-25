# DESIGN.md: The LeanGrad Book website

Direction chosen by the project owner: **calm textbook**. Maximum readability,
like a well-made public-service site: one column of text, simple static
diagrams, no motion beyond hover states, fast to read on a phone.

Dial: ENERGY 1 / RHYTHM 1 / MOTION 1

Design Read: a calm technical textbook for junior developers learning machine
learning and GPU computing from first principles, in a plain public-service
style, dial ENERGY 1 / RHYTHM 1 / MOTION 1.

## Identity

- **What it is:** the main document of the project: the book and every
  source file, generated from `docs/` and the code (`site/build.py`),
  so the site never disagrees with either.
- **Personality:** patient, exact and personal: one author talking, with
  asides and a dry sense of humour. It explains; it never sells.
- **Identity motif:** the book's visual grammar for computation. In every
  diagram about a computation, the forward direction is drawn in ink and the
  backward direction (gradients) in the accent colour, and nothing else is.
  It recurs in chapters 2, 5, 26 and 27 (gradient descent, the tape, distillation
  and GRPO).

## Palette (two core colours and one accent; neutrals don't count)

| token | light | dark | used for | reason |
|---|---|---|---|---|
| `--paper` | #FCFCFD | #14171C | background | a neutral with a slight cool bias, chosen to recede behind text |
| `--ink` | #1B1F27 | #E6E9EE | text, forward arrows | near-black with the same cool bias, for long reading |
| `--muted` | #4A5262 | #A9B1BF | secondary text, captions | secondary but still above 7:1 contrast on paper |
| `--rule` | #D8DCE3 | #2C323C | hairlines, table borders | separates without competing |
| `--code-bg` | #F1F3F6 | #1C2027 | code blocks | marks code as a different register of text |
| `--link` | #1F55A6 | #8CB4F0 | links; in figures, the data a figure is about (LeanGrad's own results, the current tile, the new cache row) | links that look like links, the convention readers already know; one highlight colour keeps figures calm |
| `--grad` | #B0233C | #F07A8C | gradients and backward arrows in diagrams only | the accent has one meaning: "the backward pass" |

Every pair is checked by script (see the delivery check below): text pairs are
at least 6.5:1 in both themes, body text at least 14.7:1, and every line or
border that carries meaning at least 6.5:1 against the page.

## Typography

- **Atkinson Hyperlegible Next** for text and headings. The Braille Institute
  designed it so that similar letters stay distinct for low-vision readers.
  That serves "maximum readability" directly.
- **Atkinson Hyperlegible Mono** for code and tape notation. It is from the
  same family, so code sits in the text without a jarring change, and it
  distinguishes 0/O and 1/l/I, which matters in code.
- Scale: body 1.125rem with 1.6 line height; h2 1.75rem; h3 1.3rem; small
  0.9rem. Measure about 65 characters.

The PDF and the EPUB embed the same two families, and DejaVu Sans for
mathematical signs they lack. The website leaves those signs to the system.

## Layout

- One column, about 42rem wide, with 16px gutters on phones. Rhythm 1: every
  chapter has the same structure, on purpose, because a textbook should be
  predictable.
- Views: Contents (the default), one chapter at a time (`#ch-1` to
  `#ch-35`), Glossary, the code index, and how the book was checked. Chapters
  end with previous/next links.
- Code pages: one per source file, the same header and column, the file
  name in the code font, a breadcrumb back to the code index, and the views
  that explain the file. The source scrolls sideways in its own box.
- Wide tables and diagrams scroll inside their own containers; the page never
  scrolls sideways.

## Figures

- Drawn as SVG by `figures/make.py` (data) and `figures/diagrams.py`
  (concepts), inlined into the page, and coloured through CSS classes so they
  follow the theme.
- Three box styles: `box` (ink outline: an operation or a step), `soft` (grey
  fill, muted outline: data, inputs, things at rest), `outline` (muted outline,
  no fill: a part of a whole, such as the mantissa).
- Text inside figures is 13 to 15 px at natural size. A figure never scales
  above its natural size, and below 34rem it scrolls sideways in its own box
  instead of shrinking its text further.

## Code

- Highlighted at build time (Pygments), so pages need no script to read.
- Syntax colours come from the palette, nothing new: comments in `--muted`
  italic, keywords bold, strings in `--link`. The accent stays reserved for
  gradients. Line numbers are muted, unselectable, and link to their line
  (`#L-42`).

## Motion

None beyond colour changes on hover and focus (MOTION 1). There is nothing to
pause, and `prefers-reduced-motion` has nothing to remove.

## Content rules

- Every number shown was measured in this repository on the machine described
  in the book (Radeon 8060S). Unmeasured values are not shown.
- No logo, no people, no testimonials. The product name is set as text.
- File names in the text link to their code pages; the site holds every
  source file, so the reader never needs the repository open.
