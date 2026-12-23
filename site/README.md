# site/: the book as a website

`docs/book.md` rendered as a website: one page, one chapter on screen at a
time, 20 figures, a light and a dark theme. Live at
**https://leangrad.mansus.org**. It is generated from the book, so the two
never disagree: edit `docs/book.md`, then rebuild.

```sh
cd python
uv run ../site/figures/make.py           # redraw the figures (CPU only)
uv run --group site ../site/build.py     # write site/index.html
python3 -m http.server 8765 --bind 127.0.0.1 --directory ../site   # then open http://127.0.0.1:8765
```

| file | what |
|---|---|
| `DESIGN.md` | the look, and the reason for each choice: palette, type, layout, rules for figures |
| `build.py` | splits the book at its headings, renders the Markdown, puts each figure where the book has a `<!-- figure: name \| caption -->` marker, writes the page |
| `style.css` | the styles; colours are tokens on `:root`, redefined for the dark theme |
| `app.js` | about 60 lines: the theme switch, the tab title, focus after navigation, keyboard scrolling of wide boxes |
| `figures/make.py` | draws the data figures from measurements and real outputs: the roofline, GEMM speeds, the planner's real levels, the trained model's attention, the learning-rate schedule, gradient descent |
| `figures/diagrams.py` | draws the conceptual diagrams (tape, GPU, Vulkan, fusion, tiling, transformer block, KV cache, GRPO, distillation) |
| `figures/*.svg` | the drawings, generated: don't edit them by hand |
| `index.html` | the complete page, generated: open it in a browser. It's what gets deployed |

How it works, in brief:

- **Chapters without a router.** All chapters are on the one page, hidden by
  CSS except the one whose id is in the address (`#ch-3`): the `:target`
  selector. The back button, bookmarks and links work with no JavaScript.
- **Figures follow the theme.** The SVGs are inlined into the page and drawn
  with CSS classes (`ink`, `grad`, `solid-link`, ...) instead of fixed
  colours, so switching to the dark theme recolours them too.
- **The visual grammar.** The forward computation is drawn in ink; gradients
  and the backward pass in the accent colour, and only those.
- **Honest numbers.** Data figures are drawn from measured values (each one
  names the program that measured it) or computed from real code and models.
  Rerun the benchmarks, update the numbers at the top of `figures/make.py`,
  and redraw.

## Deploying

The repository deploys itself on the mansus.org k3s cluster (platform docs:
`docs/app-platform/` in `mansus-org/k3s-hetzner-gitops`):

- `Dockerfile` (at the root): busybox httpd serving `site/index.html` on port
  8080. `.dockerignore` keeps everything else out of the image.
- `.k3s/values.yaml`: the host (`leangrad.mansus.org`), the port, and the
  health check. Having this file is what makes the cluster deploy the repo.
- `.github/workflows/deploy.yml`: on every push to `main`, builds the image
  and pushes it to GHCR as `sha-<commit>`; the cluster deploys that tag
  within a few minutes. A pull request gets a preview at
  `https://leangrad-pr-<number>.mansus.org`.

So publishing a change to the book is: rebuild `site/index.html`, commit,
push.
