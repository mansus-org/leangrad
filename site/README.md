# site/: the LeanGrad website

The website is the main document of this project: the book and every
source file, readable without the repository. Live at
**https://leangrad.mansus.org**. It is generated from `docs/`, from the few
strings in `site/text.toml` and from the code itself, so it always matches
them.

```sh
cd python
uv run ../site/figures/make.py           # redraw the figures (CPU only)
uv run --group site ../site/build.py     # write site/public/
python3 -m http.server 8765 --bind 127.0.0.1 --directory ../site/public   # then open http://127.0.0.1:8765
```

## Editing the book

```sh
cd python
uv run --group site ../site/edit.py --open          # the book, for editing, at http://127.0.0.1:8000
uv run --group site ../site/edit.py --open --nvim   # the same, with nvim open in this terminal
```

- **On the page.** Double-click any text, or press the ✎ that appears beside
  it, and it turns into the Markdown it comes from, in place. **Ctrl+Enter**
  (or Ctrl+S) saves it into its file, the site rebuilds (about 4 s), and the
  page reloads where you were; **Esc** cancels. Paragraphs, headings, lists,
  tables, code, figure captions, glossary entries, chapter titles and part
  names edit as Markdown lines of `docs/`. The titles, buttons, navigation and
  footer edit as strings of `site/text.toml`. The READMEs shown in the code
  index edit the same way.
- **Safe edits.** A save replaces exactly the lines the text was opened from,
  and is refused if the file changed on disk in between: copy your text,
  cancel, and the page reloads with the new file. If you remove a blank line
  between two blocks, they become one paragraph, as in any Markdown.
- **nvim, or any editor.** The server watches `docs/`, the READMEs,
  `site/text.toml` and the site's own CSS, JS and figures. Every save reloads
  the page, keeping your place. With `--nvim`, nvim opens on `docs/`, listening
  on `/tmp/leangrad-nvim.sock`, and the **nvim** button beside each text jumps
  it to that text's lines. Any nvim started as `nvim --listen
  /tmp/leangrad-nvim.sock` works the same way (`LEANGRAD_NVIM` changes the
  path).
- **Rewriting the book, section by section.** The **Rewrite view** link at
  the bottom right (or `/__rewrite/`) opens one section at a time: a chapter's
  opening, or one of its `## ` sections. On the right is your version in
  Markdown, each paragraph on one line that wraps to the pane (or rendered,
  with **Preview**). On the left is the same section as it was, rendered, or,
  with **Changes**, word by word, with what went struck through and what came
  dithered. "Beside your text" switches the left side between **the
  original** (the version the rewrite started from) and **the last commit**.
  On save, the paragraphs you changed are wrapped back at 79 columns, and the
  others keep their lines exactly.
- **Progress.** **Done, next section** (Ctrl+Enter) saves, marks the section
  done and opens the next one; the **Done** box takes the mark off again.
  Each chapter has a bar with a segment per section, sized by its words:
  solid when done, dithered when edited but not done, empty when not
  started. The bars appear in the rewrite view (with one for the whole book),
  on the book's contents, and under each chapter's title, where each section
  heading also gets a link into the rewrite view. Progress is counted in
  words, of sections marked done.
- **Figures, beside the text.** A figure is a Python function in
  `site/figures/` that returns SVG, placed by a marker line in its chapter
  (`<!-- figure: name | caption -->`).
  - **Tweak:** double-click a figure (or press its **code** button) to open
    the function that draws it beside the drawing, with the caption above.
    **Ctrl+S** saves the function, redraws the figure (about a second) and
    shows it; the page catches up behind and the panel stays open. If the
    function fails, its error shows under the drawing.
  - **Move:** drag a figure by its **⠿** handle, or move it with **↑** and
    **↓**, to put it elsewhere in its chapter. Only its marker line moves.
  - **Create:** **+ figure** beside any text starts a new figure after it:
    a function in the module of the chapter's part (`part1.py` for chapters
    1 to 7, and so on, started if the part has none yet) that draws an empty
    frame, for you to write in Python, and its marker.
  - **In nvim:** saving a module in `site/figures/` redraws its figures, and
    changing a program a chapter prints redraws the figures drawn from it.
    `site/figures_edit.py` holds the logic; `python/tests/test_figures.py`
    checks that every marker's function is found and that figures redraw
    byte for byte.
- **Where progress lives.** `docs/rewrite.toml` holds the baseline (the commit
  the rewrite started from, written the first time the editor runs) and the
  sections marked done. Commit it with your text, so your progress travels
  with the book. `site/rewrite.py` holds the logic.
- **Only for editing.** The editor's build marks every text with its file and
  lines (`data-src`, `data-lines`, `data-key`) and adds `edit.js` and
  `edit.css`; the published site has none of it. The editor doesn't build the
  PDF and the EPUB: `build.py` does. `python/tests/test_edit.py` checks that
  every line of every chapter can be edited on the page.

What `site/public/` holds:

| path | what |
|---|---|
| `index.html` | one page, one view at a time: the contents, the 35 chapters, the answers to the warm-ups and the glossary (`#contents`, `#ch-3`, `#answers-3`, `#glossary`), the code index (`#code`), and how the book was checked (`#checked`) |
| `code/<path>.html` | every source file, highlighted, with line numbers (`#L-42`) and the chapters that explain it |
| `leangrad.pdf`, `leangrad.epub` | the book to read offline, without the code pages |
| `style.css`, `app.js`, `favicon.svg` | the look, the little script there is, and the sign as the tab icon |

The sources here:

| file | what |
|---|---|
| `DESIGN.md` | the look, and the reason for each choice |
| `build.py` | the generator: turns each chapter into a view, renders Markdown (markdown-it-py) and code (Pygments), links file names to code pages and chapter numbers to their views, places the figures |
| `text.toml` | the strings around the text: the book's title and subtitle, buttons, navigation, view titles, the footer |
| `edit.py`, `edit.js`, `edit.css` | the book editor: a local server, the editing on the page, and its look |
| `rewrite.py`, `rewrite.html`, `rewrite.js`, `rewrite.css` | its rewrite view: sections, the version beside yours, progress |
| `figures_edit.py` | its figures: finding the function that draws one, redrawing, moving a marker, starting a figure |
| `ebook.py` | the PDF (WeasyPrint) and the EPUB, from the sections `build.py` renders |
| `book.css`, `print.css` | the styles of both, and those of paper only |
| `fonts/` | the fonts both embed, from google/fonts and dejavu-fonts, with their licences |
| `style.css` | the styles; the two inks are tokens on `:root`, swapped for the dark theme |
| `app.js` | the menu and the theme, the tab title, focus after navigation, old `#lesson-N` addresses, keyboard scrolling of wide boxes |
| `figures/make.py` | draws every figure (`make.py [name ...]`); its own are the data figures, from measurements and real outputs |
| `figures/diagrams.py` | draws the conceptual diagrams |
| `figures/part1.py` to `part3.py` | draw what the programs you type compute, by part |
| `figures/programs.py` | reads those programs out of `docs/`, for the figures and for `python/tests/test_programs.py` |
| `figures/*.svg` | the drawings, generated: don't edit them by hand |

How it works, in brief:

- **Views without a router.** All views are on one page, hidden by CSS
  except the one whose id is in the address: the `:target` selector. The back
  button, bookmarks and links work with no JavaScript.
- **Links do the cross-referencing.** In the text, a file name in backticks
  becomes a link to its code page, and "chapter 3" a link to its view. Each code page lists the views that mention it.
- **Figures follow the theme.** The SVGs are inlined and drawn with CSS
  classes instead of fixed colours, so the dark theme recolours them.
- **One text, three formats.** The PDF and the EPUB come from the same Markdown
  in the same build, so they can't fall behind. The build stops if the text has a
  character that none of the embedded fonts can draw. Check a changed EPUB with
  `nix-shell -p epubcheck --run 'epubcheck site/public/leangrad.epub'`.
- **Honest numbers.** Data figures come from measured values or are computed
  from real code and models; `docs/verification.md` (the "How this book was
  checked" view) records how every claim was checked.

## Deploying

The repository deploys itself on the mansus.org k3s cluster (platform docs:
`docs/app-platform/` in `mansus-org/k3s-hetzner-gitops`):

- `Dockerfile` (at the root): stage 1 runs `site/build.py` with the versions
  pinned in `python/uv.lock`; stage 2 serves `site/public/` with busybox httpd
  on port 8080.
- `.k3s/values.yaml`: the host (`leangrad.mansus.org`), the port and the
  health check. Having this file is what makes the cluster deploy the repo.
- `.github/workflows/deploy.yml`: on every push to `main`, builds the image
  and pushes it to GHCR as `sha-<commit>`; the cluster deploys that tag
  within a few minutes. A pull request gets a preview at
  `https://leangrad-pr-<number>.mansus.org`.

So publishing a change, to the book or to the code, is: commit and push.
