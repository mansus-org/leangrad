"""Python in the page, at build time. The chapters' Python runs in the
reader's browser (Pyodide, CPython on WebAssembly: site/run.js and
site/run-worker.js); this module decides which blocks can run there and how,
reads the exercises, and fetches what the page needs once into site/.cache:
Pyodide with numpy and pytest, and the datasets the book's programs download.

A Python block can run if it is a whole program: it parses, every name it
reads it defines or imports, and it imports only what the browser has (the
standard library, numpy, the engine without its GPU backends, and the files
the book saves in python/mine/). The paragraph before a block says where it
is saved ("Save it as `python/mine/attend.py`:"); a later command that runs
it (`uv run mine/vocab.py 1000`) gives its arguments.

An exercise is three fenced blocks with one id:

    ```python exercise=step file=mine/step.py     the code to complete: ___ marks what to fill in
    ```python check=step                          pytest tests, run by the Check button
    ```python solution=step                       the answer, shown on request

python/tests/test_exercises.py checks that every exercise's code fails its
checks as given, and passes them once the answer is in.
"""

from __future__ import annotations

import ast
import builtins
import gzip
import hashlib
import json
import re
import os
import shlex
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
CACHE = SITE / ".cache"

PYODIDE = "0.28.3"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
CORE = {  # Pyodide itself, checked against these; its lock file then checks the packages
    "pyodide.mjs": "635a6da3218fe4e5668da595acfe8b5ce77453d597d602f19a423dd250653441",
    "pyodide.asm.js": "b22e5831eade9ff10e6fe2c811c68688cd91f10154377b4f80debcf5bafa1e56",
    "pyodide.asm.wasm": "5effb6a1a6cc4a1a85bec4622701aa797c031e1de923cbbaf2ad47abdc4ab325",
    "python_stdlib.zip": "71fee17f88a6260ec8c9c7c063533ee59c021fdc88a1ce76247378d3c4a35f4c",
    "pyodide-lock.json": "f6e6f42f451f42affbbcddb00e8c9a3278dcbf399f57aab9f3f568839a7ff4a6",
}
PACKAGES = ["numpy", "pytest", "pyodide-http"]  # with what they depend on, from the lock file

# What the book's programs download, served from the site instead: a page may
# only read from another site that allows it, and most of these don't.
DATA = {
    "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt":
        ("co2_mm_mlo.txt", "NOAA Global Monitoring Laboratory, Mauna Loa CO2 monthly means (public domain)"),
    "https://archive.ics.uci.edu/static/public/229/skin+segmentation.zip":
        ("skin_segmentation.zip", "UCI Machine Learning Repository, Skin Segmentation (CC BY 4.0)"),
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/faithful.csv":
        ("faithful.csv", "Rdatasets, R's `faithful` (Old Faithful eruptions)"),
    "https://www.gutenberg.org/cache/epub/98/pg98.txt":
        ("pg98.txt", "Project Gutenberg, A Tale of Two Cities (public domain in the USA; its licence is in the file)"),
    "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base/train.jsonl.gz":
        ("hh-rlhf-helpful-base-train.jsonl.gz", "Anthropic, HH-RLHF helpful-base (MIT)"),
    "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base/test.jsonl.gz":
        ("hh-rlhf-helpful-base-test.jsonl.gz", "Anthropic, HH-RLHF helpful-base (MIT)"),
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl":
        ("gsm8k-test.jsonl", "OpenAI, GSM8K test set (MIT)"),
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip":
        ("sms_spam_collection.zip", "UCI Machine Learning Repository, SMS Spam Collection (CC BY 4.0)"),
}

AVAILABLE = set(sys.stdlib_module_names) | {"numpy", "leangrad", "pytest"}
DEVICES = {"vulkan", "kompute"}  # the backends that open a GPU; in the page, both are WebGPU
BUILTINS = set(dir(builtins)) | {"__file__", "__name__"}
# The engine's tape operations: a block that calls one it lacks (t.tanh) uses
# what the reader adds to the engine themselves, in chapter 7.
TAPE_OPS = set(re.findall(r"^    def (\w+)\(self", (REPO / "python" / "src" / "leangrad" / "tape.py").read_text(), re.M))
YOURS: set[str] = set()  # modules saved by such blocks (xor.py): a block that imports one is the reader's too


# ------------------------------------------------------------ the blocks

def save_target(paragraph: str) -> str | None:
    """Where the paragraph before a block says the block is saved
    ("Save it as `python/mine/x.py`:", or a paragraph ending in the name)."""
    text = " ".join(paragraph.split())
    said = re.findall(r"[Ss]ave (?:it |this |that )?as `(?:python/)?(mine/[\w/.-]+\.py)`", text)
    if said:
        return said[-1]
    end = re.search(r"`(?:python/)?(mine/[\w/.-]+\.py)`:\s*$", text)
    return end.group(1) if end else None


def args_for(file: str, later: list[str]) -> list[str]:
    """The arguments of the first command in `later` (code blocks after the
    one saved as `file`) that runs it: `uv run mine/vocab.py 1000` gives ["1000"]."""
    command = re.compile(rf"^(?:\$ )?uv run (?:--\S+ \S+ )*(?:python/)?{re.escape(file)}((?: [^#\n]*)?)", re.M)
    for code in later:
        if m := command.search(code):
            try:
                return shlex.split(m.group(1))
            except ValueError:
                return []
    return []


def saved_modules(docs: list[Path]) -> set[str]:
    """The module names of every file the book saves in python/mine/."""
    names = set()
    for doc in docs:
        text = doc.read_text()
        for m in re.finditer(r"^```python\n", text, re.M):
            before = text[:m.start()].rstrip("\n").rsplit("\n\n", 1)[-1]
            if target := save_target(before):
                names.add(Path(target).stem)
    return names


def yours(docs: list[Path], mine: set[str]) -> set[str]:
    """The modules saved by blocks that use an operation the reader adds,
    in the book's order: a block importing one of them is one too."""
    YOURS.clear()
    for doc in docs:
        text = doc.read_text()
        for m in re.finditer(r"^```python\n(.*?)^```", text, re.S | re.M):
            before = text[:m.start()].rstrip("\n").rsplit("\n\n", 1)[-1]
            if (target := save_target(before)) and kind(m.group(1), mine) == "yours":
                YOURS.add(Path(target).stem)
    return set(YOURS)


def kind(code: str, mine: set[str]) -> str:
    """"run" if the block is a whole program the browser can run; "gpu" if it
    is one that opens a GPU (in the page, through WebGPU, where the browser
    has it); "elsewhere" if it imports what the browser lacks; "yours" if it
    calls a tape operation the reader adds to the engine; "excerpt" if it is
    part of a program (it doesn't parse alone, or reads names it doesn't
    define)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "excerpt"
    defined, read, gpu = set(), set(), False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and node.module == "leangrad.gpu":
                modules += [f"leangrad.gpu.{a.name}" for a in node.names]
            for module in modules:
                parts = module.split(".")
                gpu |= parts[:2] == ["leangrad", "gpu"] and len(parts) > 2 and parts[2] in DEVICES
                if parts[0] not in AVAILABLE | mine and not (isinstance(node, ast.ImportFrom) and node.level):
                    return "elsewhere"
            defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
            if {m.split(".")[0] for m in modules} & YOURS:
                return "yours"
        elif isinstance(node, ast.Name):
            (defined if isinstance(node.ctx, (ast.Store, ast.Del)) else read).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            defined |= set(node.names)
    if read - defined - BUILTINS:
        return "excerpt"
    return "yours" if beyond_the_engine(tree) else "gpu" if gpu else "run"


def beyond_the_engine(tree: ast.Module) -> bool:
    """The block makes the engine's tape (t = Tape(), Tape from leangrad) and
    calls an operation on it the engine doesn't have: one the reader adds."""
    engine_tape = any(isinstance(n, ast.ImportFrom) and n.module == "leangrad" and any(a.name == "Tape" for a in n.names)
                      for n in ast.walk(tree))
    makes_t = any(isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "t" for x in n.targets)
                  and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "Tape"
                  for n in ast.walk(tree))
    return engine_tape and makes_t and any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "t" and n.func.attr not in TAPE_OPS and not n.func.attr.startswith("_")
        for n in ast.walk(tree))


def mark(state) -> None:
    """A markdown-it core rule: note on each Python fence where it is saved
    and the arguments it runs with (token.meta), for the fence renderer."""
    tokens = state.tokens
    for i, token in enumerate(tokens):
        if token.type != "fence" or token.info.split()[:1] != ["python"]:
            continue
        attrs = dict(a.split("=", 1) for a in token.info.split()[1:] if "=" in a)
        token.meta = dict(token.meta or {}, **attrs)
        if attrs:
            continue  # an exercise's parts say what they are
        if i >= 2 and tokens[i - 1].type == "paragraph_close" and tokens[i - 2].type == "inline":
            if target := save_target(tokens[i - 2].content):
                later = [t.content for t in tokens[i + 1:i + 30] if t.type in ("fence", "code_block")]
                token.meta.update(save=target, args=args_for(target, later))


def attributes(meta: dict, code: str, mine: set[str]) -> str:
    """The data- attributes of a Python block's <pre>, for site/run.js."""
    how = kind(code, mine)
    if how not in ("run", "gpu"):
        return f' data-norun="{how}"' if how in ("elsewhere", "yours") else ""
    out = " data-run" + (" data-gpu" if how == "gpu" else "")
    if save := meta.get("save"):
        out += f' data-file="{save}"'
    if args := meta.get("args"):
        out += f' data-args="{html_escape(json.dumps(args))}"'
    return out


def commands(out: str) -> str:
    """`uv run examples/perceptron.py --no-fuse` in the text names a program
    the page can run (on the GPU, through WebGPU): mark it for run.js, with
    the file it runs and its arguments. Before breakable_paths, which would
    break the command's path; commands with a --group need what the browser lacks."""
    def one(m: re.Match) -> str:
        try:
            args = shlex.split(html_unescape(m.group(2)))
        except ValueError:
            return m.group(0)
        if any(a.startswith(("[", "<")) or not a.isascii() for a in args):   # a usage line (--beta β), not a command
            return m.group(0)
        return (f'<code data-command="python/{m.group(1)}" data-args="{html_escape(json.dumps(args))}">'
                f'uv run {m.group(1)}{m.group(2)}</code>')
    return re.sub(r"<code>uv run (examples/\w+\.py)((?: [^<]*)?)</code>", one, out)


def html_unescape(s: str) -> str:
    return s.replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def exercises(docs: list[Path]) -> dict[str, dict[str, str]]:
    """Every exercise in the docs: {id: {"exercise", "check", "solution",
    "file", "doc"}}, for the tests."""
    found: dict[str, dict[str, str]] = {}
    for doc in docs:
        for m in re.finditer(r"^```python ([^\n]*)\n(.*?)^```", doc.read_text(), re.S | re.M):
            attrs = dict(a.split("=", 1) for a in m.group(1).split() if "=" in a)
            for part in ("exercise", "check", "solution"):
                if part in attrs:
                    entry = found.setdefault(attrs[part], {"doc": doc.name})
                    entry[part] = m.group(2)
                    if "file" in attrs:
                        entry["file"] = attrs["file"]
    return found


# ------------------------------------------------------------ the files the page needs

def fetch(url: str, path: Path, sha256: str | None = None) -> Path:
    """`url` into `path`, once (site/.cache), checked against `sha256` if given."""
    def good() -> bool:
        return path.exists() and (sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256)
    if not good():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(path)
        if not good():
            path.unlink()
            raise RuntimeError(f"{url} isn't the file this build expects (sha256)")
    return path


def place(cached: Path, target: Path) -> None:
    """A cached file in the built site: linked if it can be (the editor
    rebuilds the site on every save), else copied."""
    try:
        os.link(cached, target)
    except OSError:
        shutil.copy(cached, target)


def gzipped(cached: Path) -> Path:
    """`cached`.gz beside it, made once."""
    gz = cached.with_name(cached.name + ".gz")
    if not gz.exists() or gz.stat().st_mtime < cached.stat().st_mtime:
        gz.write_bytes(gzip.compress(cached.read_bytes(), 9, mtime=0))
    return gz


def vendor(out: Path) -> tuple[str, dict[str, str]]:
    """Put Pyodide, the engine and the datasets in the built site: out/pyodide/,
    out/run/leangrad.zip, out/data/. Returns a line for the build's report and
    the datasets' addresses ({book's URL: path in the site}). Nothing here
    stops the build: a site without it just has no Run buttons, or a program
    that can't download its data says so."""
    notes, data = [], {}
    try:
        pyodide = out / "pyodide"
        pyodide.mkdir(parents=True)
        files = [fetch(CDN + name, CACHE / "pyodide" / name, sha) for name, sha in CORE.items()]
        packages = json.loads((CACHE / "pyodide" / "pyodide-lock.json").read_text())["packages"]
        wanted, todo = set(), list(PACKAGES)
        while todo:
            name = todo.pop()
            if name not in wanted:
                wanted.add(name)
                todo += packages[name].get("depends", [])
        files += [fetch(CDN + packages[n]["file_name"], CACHE / "pyodide" / packages[n]["file_name"], packages[n]["sha256"])
                  for n in sorted(wanted)]
        for f in files:
            place(f, pyodide / f.name)
            if f.suffix in (".wasm", ".js", ".mjs", ".json"):  # busybox httpd serves x.gz to a browser that takes gzip
                place(gzipped(f), pyodide / f"{f.name}.gz")
        notes.append(f"Pyodide {PYODIDE} with {', '.join(PACKAGES)}")
    except Exception as e:  # noqa: BLE001: no network, a changed file: the site works without it
        shutil.rmtree(out / "pyodide", ignore_errors=True)
        print(f"warning: no Python in the page: {e}", file=sys.stderr)
        notes.append("no Python in the page")
    engine = REPO / "python" / "src"
    (out / "run").mkdir(exist_ok=True)
    with zipfile.ZipFile(out / "run" / "leangrad.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((engine / "leangrad").rglob("*.py")):
            z.write(f, f.relative_to(engine))
    with zipfile.ZipFile(out / "run" / "gpu.zip", "w", zipfile.ZIP_DEFLATED) as z:   # the GPU in the page: the kernels
        for f in sorted((REPO / "gpu" / "wgsl").glob("*.wgsl")):                     # in WGSL, and the engine's checks
            z.write(f, f.relative_to(REPO))
        z.write(REPO / "python" / "tests" / "test_engine.py", "book/tests/test_engine.py")
    with zipfile.ZipFile(out / "run" / "repo.zip", "w", zipfile.ZIP_DEFLATED) as z:  # as in the repository, at /:
        for f in [*sorted((REPO / "docs").glob("*.md")),                             # the chapters (../docs from
                  *sorted((REPO / "LeanGrad").rglob("*.lean")),                      # python/), and what the examples
                  *sorted((REPO / "python" / "examples").glob("*.py"))]:             # read and run
            z.write(f, f.relative_to(REPO))
    (out / "data").mkdir(exist_ok=True)
    readme = ["Copies of the data the book's programs download, so they can run in the browser.\n"]
    for url, (name, source) in DATA.items():
        try:
            place(fetch(url, CACHE / "data" / name), out / "data" / name)
            data[url] = f"data/{name}"
            readme.append(f"{name}: {source}\n  from {url}\n")
        except Exception as e:  # noqa: BLE001
            print(f"warning: no copy of {url}: {e}", file=sys.stderr)
    (out / "data" / "README.txt").write_text("\n".join(readme))
    size = sum(f.stat().st_size for f in (out / "data").iterdir())
    notes.append(f"{len(data)} datasets ({size / 1e6:.0f} MB)")
    return "Python in the page: " + "; ".join(notes), data
