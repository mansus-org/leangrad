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

The book is edited with **the book editor**, [mansus-org/books](https://github.com/mansus-org/books):
on the page, section by section beside the original, with its figures, and
online with sign-in; every change is a draft until someone commits the book's
drafts to `main`. This repository is a book to it through `book.toml` at the
root: where the chapters, the introduction, the strings, the progress
(`docs/rewrite.toml`) and the figures are, and two commands:

```sh
cd python
uv run --group site ../site/build.py --edit --no-books --out <folder>   # the site, every text marked for editing
uv run ../site/figures/make.py <name> ...                                # figures redrawn by name
```

In the `--edit` build every text names the file and lines it comes from
(`data-src`, `data-lines`; `data-key` for a string of `site/text.toml`;
`data-figure` for a figure), and every page refers to `edit.css` and `edit.js`,
which the editor serves; the published site has none of it.
`python/tests/test_edit.py` checks that every line of every chapter is marked.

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

## Python in the page

Most of the book's Python runs in the reader's browser, with Pyodide (CPython
on WebAssembly): `site/run.py` decides at build time what can run and how,
`site/run.js` puts the buttons on the page, and `site/run-worker.js` runs the
code in a worker, so a long run never freezes the page.

- **What runs.** A Python block gets Run, Edit and Reset if it is a whole
  program: it parses, every name it reads it defines or imports, and it imports
  only the standard library, numpy, the engine (not its GPU backends) and files
  the book saves in `python/mine/`. A block that needs a GPU, or packages the
  browser lacks, gets a line saying so; an excerpt gets nothing.
- **Saved files.** "Save it as `python/mine/attend.py`:" before a block makes
  Run save it there, in the browser (IndexedDB), and later blocks import the
  reader's version; where the reader hasn't run it, the book's version stands
  in. A later `uv run mine/vocab.py 1000` gives the block its arguments.
- **Data.** The datasets the programs download (`run.py`'s `DATA`) are copied
  into the site at `data/`, and `urllib` in the page reads those copies; the
  code in the book is unchanged. The chapters themselves are at `../docs`.
- **What the build fetches.** Pyodide, numpy and pytest from Pyodide's CDN,
  checked against pinned SHA-256s, and the datasets: once, into `site/.cache/`.
  If that fails the build still finishes, without Run buttons.

### The GPU in the page

A program that opens a GPU (`from leangrad.gpu import vulkan`) runs on the
reader's GPU through WebGPU: in the page, `leangrad.gpu.vulkan` and `kompute`
are `python/src/leangrad/gpu/webgpu.py`, a third backend, so the book's code
is unchanged. Its kernels are `gpu/wgsl/`, which `gpu/make_wgsl.py` writes
from the GLSL (`tests/test_wgsl.py` checks they are up to date). Python waits
for the GPU with JSPI, which Chrome and Edge have; elsewhere a GPU block says
it needs them. A command in the text that runs an example
(`uv run examples/perceptron.py --no-fuse`) gets a Run here button; the
examples, the docs and the Lean sources sit at `/python/examples`, `/docs`
and `/LeanGrad`, as in the repository, so their paths work. A block that
calls a tape operation the engine lacks (the reader's `t.tanh` of chapter 7)
says so instead of failing.

On Chromium's software GPU (SwiftShader, headless) 42 of the engine's 43 GPU
checks pass in the page; the other, rope, is off by 2e-4 there, within what
WGSL allows sin and cos (2^-11) but not within the check's 1e-5.

### Exercises

An exercise is three fenced blocks with one name, in the chapter's Markdown,
under its "Fill in the code" section:

    ```python exercise=mse file=mine/ex_mse.py
    (the code to complete: ___ marks what to fill in)
    ```
    ```python check=mse
    (pytest tests, importing from ex_mse; Check runs them in the page)
    ```
    ```python solution=mse
    (the answer: hidden until the reader asks for it)
    ```

The file is always `mine/ex_<name>.py`, so an exercise never overwrites a file
the book saves; it may import those (`from neuron import X`).
`python/tests/test_exercises.py` checks that every exercise's code fails its
checks as given and passes them with its answer in place. In the PDF and the
EPUB an exercise shows its code and its checks, not its answer.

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
