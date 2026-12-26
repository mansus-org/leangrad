/* Python for the book's pages, in a worker so a long run never freezes the
   page: Pyodide (CPython on WebAssembly), numpy, the book's engine, and the
   reader's own python/mine/, kept in the browser (IndexedDB) between visits.
   run.js sends {type: "run" | "check", id, code, file, args, book, checks}
   and gets {type: "status" | "out" | "done", id, ...} back. Built by
   site/build.py with the files run.py fetches: pyodide/, run/, data/. */
import { loadPyodide } from "./pyodide/pyodide.mjs";

const here = (path) => new URL(path, self.location).href;
let py = null;   // Pyodide, once started
const JSPI = typeof WebAssembly.Suspending === "function";
let current = 0; // the id of the run in progress, for its output

const DRIVER = `
import io, json, os, re, runpy, sys, time, traceback

BOOK, MINE, BOOKS, CHECKS = "/book", "/book/mine", "/book/book_mine", "/book/checks"
sys.dont_write_bytecode = True  # an edit saved within the same second must never run as the old code

def prepare(book_files):
    """The book's versions of the files saved before this block (book_mine/),
    behind the reader's own (mine/); modules from either loaded afresh."""
    for root, dirs, files in os.walk(BOOKS, topdown=False):
        for f in files:
            os.remove(os.path.join(root, f))
    for path, code in book_files.items():
        target = os.path.join(BOOKS, path.removeprefix("mine/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write(code)
    for name, module in list(sys.modules.items()):
        if (getattr(module, "__file__", None) or "").startswith((MINE, BOOKS, CHECKS)):
            del sys.modules[name]
    sys.path[:] = [MINE, BOOKS, BOOK] + [p for p in sys.path if p not in (MINE, BOOKS, BOOK)]
    os.chdir(BOOK)

def place(code, file):
    """The block's code as the file it is saved as (yours, in mine/), or as a scratch file."""
    path = os.path.join(MINE, file.removeprefix("mine/")) if file else os.path.join(BOOKS, "_block.py")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(code)
    return path

def explain(e, path):
    """The error as the reader needs it: their own lines, not the runner's;
    and an unfilled ___ named as such."""
    if isinstance(e, NameError) and getattr(e, "name", "") == "___":
        tb = traceback.extract_tb(e.__traceback__)
        line = next((f.lineno for f in reversed(tb) if f.filename == path), None)
        return json.dumps({"blank": line})
    frames = [f for f in traceback.extract_tb(e.__traceback__) if not f.filename.startswith(("/lib/", "<frozen", "<exec>"))]
    text = "Traceback (most recent call last):\\n" + "".join(traceback.format_list(frames))
    text += "".join(traceback.format_exception_only(type(e), e))
    print(text, file=sys.stderr, end="")
    return None

def run(code, file, args, book_files, existing=""):
    prepare(book_files)
    path = existing or place(code, file)      # existing: a file of the repository (/python/examples/...)
    sys.path.insert(0, os.path.dirname(path))  # as \`python file.py\` does: its folder first
    sys.argv = [existing.removeprefix("/python/") if existing else file or "block.py", *args]
    start, blank, ok = time.perf_counter(), None, True
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        ok = e.code in (None, 0)
    except BaseException as e:
        ok, blank = False, explain(e, path)
    return json.dumps({"ok": ok, "seconds": round(time.perf_counter() - start, 2),
                       "blank": json.loads(blank)["blank"] if blank else None})

def check(code, file, checks, name, book_files):
    import pytest
    prepare(book_files)
    path = place(code, file)
    os.makedirs(CHECKS, exist_ok=True)
    test = os.path.join(CHECKS, f"test_{name}.py")
    with open(test, "w") as f:
        f.write(checks)
    results = []
    class Collect:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.outcome == "failed":
                results.append({"name": report.nodeid.split("::")[-1], "passed": report.passed,
                                "message": "" if report.passed else str(report.longreprtext)[-1500:]})
        def pytest_collectreport(self, report):
            if report.failed:
                results.append({"name": "loading your code", "passed": False,
                                "message": str(report.longreprtext)[-1500:]})
    blank = None
    try:
        compile(code, path, "exec")
    except SyntaxError as e:
        results.append({"name": "reading your code", "passed": False, "message": f"line {e.lineno}: {e.msg}"})
    else:
        if re.search(r"(?<![\\w.])___(?!\\w)", code):
            blank = next(i for i, line in enumerate(code.splitlines(), 1) if re.search(r"(?<![\\w.])___(?!\\w)", line))
        else:
            out = io.StringIO()
            sys.stdout, sys.stderr = out, out
            try:
                pytest.main(["-q", "-p", "no:cacheprovider", "--tb=short", "--no-header", test], plugins=[Collect()])
            finally:
                sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    return json.dumps({"results": results, "blank": blank})
`;

async function start(data) {
  post({ type: "status", text: "loading" });
  py = await loadPyodide({ indexURL: here("./pyodide/") });
  py.setStdout({ batched: (s) => post({ type: "out", id: current, stream: "out", text: s + "\n" }) });
  py.setStderr({ batched: (s) => post({ type: "out", id: current, stream: "err", text: s + "\n" }) });
  await py.loadPackage(["numpy", "pyodide-http"], { messageCallback: () => {} });
  const engine = await (await fetch(here("./run/leangrad.zip"))).arrayBuffer();
  py.FS.mkdirTree("/book/book_mine");
  py.unpackArchive(engine, "zip", { extractDir: "/book" });
  const repo = await (await fetch(here("./run/repo.zip"))).arrayBuffer();   // /docs, /LeanGrad, /python/examples
  py.unpackArchive(repo, "zip", { extractDir: "/" });
  const gpu = await (await fetch(here("./run/gpu.zip"))).arrayBuffer();     // /gpu/wgsl/, /book/tests/test_engine.py
  py.unpackArchive(gpu, "zip", { extractDir: "/" });
  py.FS.mkdirTree("/book/mine");
  py.FS.mount(py.FS.filesystems.IDBFS, {}, "/book/mine");
  await sync(true);
  // The book's programs download their data from its sources; here they get the site's copies.
  const mirror = Object.fromEntries(Object.entries(data || {}).map(([url, path]) => [url, here("./" + path)]));
  py.globals.set("MIRROR", py.toPy(mirror));
  py.runPython(`
import pyodide_http, urllib.request
pyodide_http.patch_all()
_urlopen, _MIRROR = urllib.request.urlopen, dict(MIRROR)
def _mirrored(url, *args, **kwargs):
    address = url if isinstance(url, str) else url.full_url
    if address in _MIRROR:
        url = _MIRROR[address] if isinstance(url, str) else urllib.request.Request(_MIRROR[address], headers=dict(url.header_items()))
    return _urlopen(url, *args, **kwargs)
urllib.request.urlopen = _mirrored
del MIRROR

# The GPU here is WebGPU: the book's "from leangrad.gpu import vulkan" gets the WebGPU backend.
import os, sys
sys.path.insert(0, "/book")
import leangrad.gpu
os.environ["LEANGRAD_WGSL_DIR"] = "/gpu/wgsl"
from leangrad.gpu import webgpu
for _name in ("vulkan", "kompute"):
    sys.modules["leangrad.gpu." + _name] = webgpu
    setattr(leangrad.gpu, _name, webgpu)
` + DRIVER);
}

function sync(load) {
  return new Promise((resolve) => py.FS.syncfs(load, () => resolve()));
}

function post(message) {
  self.postMessage(message);
}

let ready = null;
self.onmessage = async ({ data: m }) => {
  try {
    ready = ready || start(m.data);
    await ready;
  } catch (e) {
    post({ type: "done", id: m.id, unavailable: String(e && e.message || e) });
    return;
  }
  current = m.id;
  post({ type: "status", id: m.id, text: "running" });
  const book = py.toPy(m.book || {}), args = py.toPy(m.args || []);
  try {
    let result;
    // With JSPI, Python can wait for the GPU (pyodide.ffi.run_sync): call it so.
    const call = (name, ...a) => (JSPI ? py.globals.get(name).callPromising(...a) : py.globals.get(name)(...a));
    if (m.type === "check") {
      await py.loadPackage(["pytest"], { messageCallback: () => {} });
      result = await call("check", m.code, m.file || "", m.checks, m.name, book);
    } else {
      result = await call("run", m.code || "", m.file || "", args, book, m.path ? "/" + m.path : "");
    }
    await sync(false);
    post({ type: "done", id: m.id, ...JSON.parse(result) });
  } catch (e) {
    post({ type: "done", id: m.id, ok: false, error: String(e && e.message || e) });
  } finally {
    book.destroy();
    args.destroy();
  }
};
