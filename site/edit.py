"""The book editor: the website, built for editing, at http://127.0.0.1:8000.

    cd python && uv run --group site ../site/edit.py [--port 8000] [--open] [--nvim]

Double-click any text on the page (or press the ✎ beside it): it turns into
the Markdown it comes from, in place. Ctrl+Enter (or Ctrl+S) saves it into its
file (a chapter in docs/, a README, or site/text.toml for the titles, buttons
and footer), the site rebuilds, and the page reloads where you were. Esc
cancels. Edits replace exactly the lines they were opened from, and a save is
refused if the file changed on disk in between.

Any other editor works too: the server watches docs/, the READMEs,
site/text.toml and the site's own files, and every save reloads the page.
With --nvim, nvim opens in this terminal, listening on a socket, and the
"nvim" button beside each text jumps it to that text's lines. Without --nvim,
the button works with any nvim started as  nvim --listen /tmp/leangrad-nvim.sock

To rewrite the book section by section, open the rewrite view (the link at
the bottom right, or /__rewrite/): your section's Markdown on the right, the
same section as it was on the left (the version the rewrite started from, or
the last commit), each chapter's progress as a bar, and a Done mark per
section. docs/rewrite.toml keeps the progress (site/rewrite.py).

Figures are Python functions (site/figures/). Double-click a figure, or press
its "code" button: the function that draws it opens beside the drawing, and
Ctrl+S saves it and redraws the figure. Drag a figure by its handle, or move it
with its arrows, to put it elsewhere in the chapter; "+ figure" beside any text
starts a new one after it, as an empty frame in its part's module, to draw in
Python (site/figures_edit.py). Saving a figure module in nvim redraws its
figures, and changing a program in a chapter redraws the figures drawn from it.

Online (--online, with --bind 0.0.0.0 behind the cluster's HTTPS), the same
editor asks for a login and a password, and every save is a commit to main,
under the signed-in person's name, pushed with the editor's deploy key; it
takes in what others push every minute. site/online.py has the settings.

The PDF and the EPUB are not built here; site/build.py builds them.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlsplit

import build
import figures_edit
import online
import rewrite

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
SOCKET = os.environ.get("LEANGRAD_NVIM", "/tmp/leangrad-nvim.sock")


# ---------------------------------------------------------------- editing files

def editable(file: str) -> Path:
    """The path of a text the editor may change: Markdown in the repository, or
    site/text.toml. Anything else raises ValueError."""
    path = (REPO / file).resolve()
    if not path.is_relative_to(REPO) or any(p.startswith(".") for p in path.relative_to(REPO).parts):
        raise ValueError(f"not in the repository: {file}")
    if path.suffix != ".md" and path != SITE / "text.toml":
        raise ValueError(f"not a text the editor changes: {file}")
    if not path.is_file():
        raise ValueError(f"no such file: {file}")
    return path


def read_lines(path: Path, first: int, last: int) -> str:
    """Lines `first` to `last` of a file, counted from 1."""
    return "\n".join(path.read_text().split("\n")[first - 1:last])


def replace_lines(text: str, first: int, last: int, old: str, new: str) -> str:
    """`text` with lines `first` to `last` replaced by `new`. Raises
    ValueError if those lines are no longer `old` (the file changed since the
    editor read them). An empty `new` deletes the lines, with a blank line
    they leave doubled."""
    lines = text.split("\n")
    if not 1 <= first <= last <= len(lines) or "\n".join(lines[first - 1:last]) != old:
        raise ValueError("the file changed since this text was opened")
    replacement = new.rstrip("\n").split("\n") if new.strip() else []
    lines[first - 1:last] = replacement
    if not replacement and 1 < first <= len(lines) and lines[first - 2] == "" and lines[first - 1] == "":
        del lines[first - 1]
    return "\n".join(lines)


def get_key(text: str, key: str) -> str:
    section, name = key.split(".")
    return tomllib.loads(text)[section][name]


def set_key(text: str, key: str, old: str, new: str) -> str:
    """site/text.toml with `key` (section.name) set to `new`, the rest of the
    file as it was. Raises ValueError if its value is no longer `old`."""
    if get_key(text, key) != old:
        raise ValueError("the file changed since this text was opened")
    section, name = key.split(".")
    lines, current = text.split("\n"), None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1].strip()
        elif current == section and stripped.split("=", 1)[0].strip() == name and "=" in stripped:
            lines[i] = f"{name} = {json.dumps(new.strip(), ensure_ascii=False)}"  # a JSON string is a TOML basic string
            out = "\n".join(lines)
            if get_key(out, key) != new.strip():
                raise ValueError("that value can't be written on one line")
            return out
    raise ValueError(f"no {key} in site/text.toml")


# ---------------------------------------------------------------- building and watching

class Builder:
    """Builds the editor's site into a fresh directory, swaps it in, and
    counts versions, so pages know when to reload."""

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="leangrad-edit-"))
        self.retired: list[Path] = []
        self.version = 0
        self.reason = ""  # why the last build ran: pages use it to tell their own saves from others'
        self.error = ""
        self.changed = threading.Condition()
        self.lock = threading.Lock()
        self.seen = self.stamp()
        self.programs = {p: figures_edit.programs_of(p) for p in rewrite.chapters()}
        self.redraws = True  # online, saves redraw what they change and commit it; the watcher leaves the files alone

    def watched(self) -> list[Path]:
        files = list((REPO / "docs").rglob("*.md")) + [REPO / f for f in build.sources() if f.endswith(".md")]
        files += [SITE / n for n in ("text.toml", "style.css", "app.js", "edit.css", "edit.js", "build.py", "ebook.py")]
        return files + list((SITE / "figures").glob("*.svg")) + list((SITE / "figures").glob("*.py"))

    def stamp(self) -> dict[Path, float]:
        return {p: p.stat().st_mtime for p in self.watched() if p.exists()}

    def rebuild(self, reason: str, if_changed: bool = False) -> None:
        with self.lock:
            files = self.stamp()  # before building: a change made while it builds starts another build
            if if_changed and files == self.seen:  # someone else's build already took it in
                return
            started = time.perf_counter()
            if any(p.name in ("build.py", "ebook.py") and self.seen.get(p) != t for p, t in files.items()):
                importlib.reload(build.ebook)
                importlib.reload(build)
            new = Path(tempfile.mkdtemp(prefix="leangrad-edit-"))
            try:
                build.build(new, edit=True, books=False)
                self.error = ""
            except Exception as e:  # a typo in a file shouldn't stop the editor: say it, keep the last good site
                self.error = f"{type(e).__name__}: {e}"
                shutil.rmtree(new, ignore_errors=True)
                print(f"build failed ({reason}): {self.error}", flush=True)
            else:  # the build before stays one round more: a page may still be loading from it
                for stale in self.retired:
                    shutil.rmtree(stale, ignore_errors=True)
                self.retired, self.root = [self.root], new
                print(f"rebuilt in {time.perf_counter() - started:.1f} s ({reason})", flush=True)
            self.seen = files
            with self.changed:
                self.version += 1
                self.reason = reason
                self.changed.notify_all()

    def watch(self) -> None:
        while True:
            time.sleep(0.4)
            now = self.stamp()
            if now != self.seen:
                names = sorted({p.relative_to(REPO).as_posix() for p in set(now) | set(self.seen)
                                if now.get(p) != self.seen.get(p)})
                time.sleep(0.15)  # editors write in steps; let them finish
                if self.redraws:
                    self.redraw({p for p in set(now) | set(self.seen) if now.get(p) != self.seen.get(p)})
                self.rebuild(", ".join(names[:3]) + (" …" if len(names) > 3 else ""), if_changed=True)

    def redraw(self, changed: set[Path]) -> None:
        """Before a rebuild: redraw the figures whose module changed, and those
        drawn from a chapter's programs, if they changed."""
        names = set(figures_edit.drawn_by({p for p in changed if p.suffix == ".py" and p.parent == SITE / "figures"}))
        for path in changed:
            if path.parent == REPO / "docs" and path in self.programs and path.exists():
                now = figures_edit.programs_of(path)
                if now != self.programs[path]:
                    self.programs[path] = now
                    names |= set(figures_edit.of_chapter(int(path.name[:2])))
        if names:
            problem = figures_edit.draw(sorted(names))
            print(f"redrew {len(names)} figure(s)" + (f": {problem.splitlines()[-1]}" if problem else ""), flush=True)


# ---------------------------------------------------------------- the server

def figure_view(name: str) -> dict:
    """A figure for the editor's figure panel: the function that draws it, and the drawing."""
    module, first, last = figures_edit.locate(name)
    svg = SITE / "figures" / f"{name}.svg"
    return {"name": name, "file": module.relative_to(REPO).as_posix(), "lines": f"{first}-{last}",
            "text": read_lines(module, first, last), "svg": svg.read_text() if svg.exists() else ""}


def nvim_jump(path: Path, line: int) -> str:
    """Show `path` at `line` in the nvim listening on SOCKET; '' or what went wrong."""
    if not os.path.exists(SOCKET):
        return f"no nvim is listening on {SOCKET}. Start one with:  nvim --listen {SOCKET}"
    keys = f"<C-\\><C-N>:drop +{line} {path}<CR>zz"
    done = subprocess.run(["nvim", "--server", SOCKET, "--remote-send", keys], capture_output=True, text=True)
    return done.stderr.strip()


def preview(markdown: str) -> str:
    """A section as HTML, for the rewrite view: its figures drawn, links as written."""
    figures = []

    def place(m) -> str:
        svg = SITE / "figures" / f"{m.group(1)}.svg"
        figures.append(f'<figure class="fig"><div class="scroll">{svg.read_text() if svg.exists() else ""}</div>'
                       f'<figcaption>{build.md.renderInline(m.group(2))}</figcaption></figure>')
        return f"\n\nFIGURE{len(figures) - 1}HERE\n\n"

    out = build.md.render(build.FIGURE.sub(place, markdown))
    for i, fig in enumerate(figures):
        out = out.replace(f"<p>FIGURE{i}HERE</p>", fig)
    return out


def chapter(name: str) -> Path:
    """docs/<name>, if it is a chapter."""
    if not re.fullmatch(r"\d\d-[\w-]+\.md", name or ""):
        raise ValueError(f"not a chapter: {name}")
    return editable(f"docs/{name}")


def section_view(name: str, index: int, against: str) -> dict:
    """One section for the rewrite view: your text, and the same section in an
    older version (the baseline, or the last commit)."""
    path = chapter(name)
    now = rewrite.sections(path.read_text())
    s = now[index]
    state = rewrite.load()
    ref = state["baseline"] if against == "original" else "HEAD"
    then = rewrite.sections(rewrite.version(ref, path) or "")
    old = rewrite.match(s, now, then)
    return {"file": name, "index": s.index, "heading": s.heading, "slug": s.slug, "lines": f"{s.first}-{s.last}",
            "text": s.text, "flow": rewrite.unwrap(s.text), "html": preview(s.text), "done": s.slug in state["done"].get(name, []),
            "old": {"text": old.text if old else "", "html": preview(old.text) if old else "", "found": old is not None,
                    "ref": (rewrite.git("log", "-1", "--format=%h, %cs", ref) or ref).strip()}}


SAVES = ("/__edit/save", "/__rewrite/save", "/__rewrite/done", "/__figure/save", "/__figure/move", "/__figure/new")
OPEN = ("/__health", "/__auth/login", "/__auth/logout", "/style.css", "/favicon.svg")  # online, without signing in


def commit_message(path: str, data: dict, answer: dict) -> str:
    """What a save says in git, online."""
    if path == "/__edit/save":
        return f"Edit {data['file']}" + (f": {data['key']}" if "key" in data else f", lines {data['lines']}")
    if path == "/__rewrite/save":
        first = data.get("old", "").split("\n", 1)[0]
        return f"Rewrite docs/{data['file']}: " + (first[3:].strip() if first.startswith("## ") else "the opening")
    if path == "/__rewrite/done":
        return (f"Rewrite progress: docs/{data['file']}, {data.get('slug') or 'the opening'} "
                f"{'done' if data.get('done') else 'not done'}")
    if path == "/__figure/save":
        return f"Redraw figure {data['name']}"
    if path == "/__figure/move":
        return f"Move figure {data['name']} in {data['file']}"
    return f"Start figure {answer.get('name', '')} in {data['file']}"


def handler(builder: Builder, live: tuple[online.Settings, online.Guard, online.Git] | None = None):
    class Handler(SimpleHTTPRequestHandler):
        person = None  # online: who is signed in
        captured = None  # online: a save's answer, held until its commit is pushed
        def translate_path(self, path: str) -> str:
            self.directory = str(builder.root)  # the current build, whichever directory that is
            return super().translate_path(path)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args) -> None:  # quiet: the console is for builds
            pass

        def send_file(self, path: Path | bytes, kind: str) -> None:
            body = path if isinstance(path, bytes) else path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply(self, status: int, data: dict) -> None:
            if self.captured is not None:
                self.captured[:] = [status, data]
                return
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        # ------------------------------------------------ online: signing in

        def redirect(self, where: str, cookie: str = "") -> None:
            self.send_response(303)
            self.send_header("Location", where)
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()

        def sign_in_page(self, problem: str = "", status: int = 200) -> None:
            settings = live[0]
            page = online.SIGN_IN.format(fonts=build.FONTS, branch=settings.branch, repo=settings.repo,
                                         problem=f"<p class='missing'>{problem}</p>" if problem else "")
            body = page.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def address(self) -> str:  # behind the cluster's ingress, the first forwarded address is the client's
            return (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()

        def gate(self, url, method: str) -> bool:
            """Online: True if the request may go on; else it has been answered."""
            settings, guard, _ = live
            if url.path == "/__health":
                self.send_file(b"ok", "text/plain")
                return False
            if url.path == "/__auth/logout":
                guard.sign_out(self.headers.get("Cookie"))
                self.redirect("/__auth/login", f"{guard.COOKIE}=; Path=/; Max-Age=0")
                return False
            if url.path == "/__auth/login" and method == "GET":
                self.sign_in_page()
                return False
            if url.path == "/__auth/login":
                form = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
                try:
                    sid = guard.sign_in(form.get("login", [""])[0].strip(), form.get("password", [""])[0], self.address())
                except PermissionError as e:
                    self.sign_in_page(str(e), 401)
                    return False
                secure = "; Secure" if settings.url.startswith("https:") else ""
                self.redirect("/", f"{guard.COOKIE}={sid}; Path=/; HttpOnly; SameSite=Lax; Max-Age={guard.LIFE}{secure}")
                return False
            if url.path in OPEN:
                return True
            self.person = guard.person(self.headers.get("Cookie"))
            if self.person is None:
                if url.path.startswith("/__"):
                    self.reply(401, {"error": "Signed out: sign in again."})
                else:
                    self.redirect("/__auth/login")
                return False
            if method == "POST":  # a save must come from the editor's own pages, not another site's
                own = urlsplit(settings.url)
                came = urlsplit(self.headers.get("Origin") or self.headers.get("Referer") or "")
                if (came.scheme, came.netloc) != (own.scheme, own.netloc):
                    self.reply(403, {"error": "That request didn't come from the editor."})
                    return False
            return True

        def save_online(self, path: str, data: dict) -> None:
            """A save, online: from GitHub's latest, applied, committed as the
            signed-in person and pushed; retried once if someone pushed between."""
            _, _, git = live
            for attempt in (1, 2):
                with git.lock:
                    try:
                        git.sync()
                    except RuntimeError as e:
                        return self.send_reply(503, {"error": f"GitHub can't be reached: {e}"})
                    self.captured = []
                    try:
                        self.dispatch(path, data)
                        status, answer = self.captured
                    finally:
                        self.captured = None
                    if status != 200:
                        git.sync()
                        return self.send_reply(status, answer)
                    self.redraw_changed(git.changed())
                    try:
                        sha = git.save(commit_message(path, data, answer), self.person)
                    except RuntimeError as e:
                        git.sync()  # the clone as GitHub has it again
                        if str(e).startswith("rejected") and attempt == 1:
                            continue
                        return self.send_reply(409 if str(e).startswith("rejected") else 502,
                                               {"error": f"Not saved: the push to GitHub failed ({e}). Copy your text and reload."})
                    return self.send_reply(200, {**answer, "commit": sha})

        def send_reply(self, status: int, data: dict) -> None:
            self.captured = None
            self.reply(status, data)

        def redraw_changed(self, files: list[str]) -> None:
            """Online: a save that changed a program in a chapter redraws the
            figures drawn from it, so the commit carries them too."""
            names = []
            for f in files:
                path = REPO / f
                if path in builder.programs and path.exists():
                    now = figures_edit.programs_of(path)
                    if now != builder.programs[path]:
                        builder.programs[path] = now
                        names += figures_edit.of_chapter(int(path.name[:2]))
            if names:
                figures_edit.draw(sorted(set(names)))

        # ------------------------------------------------ the editor

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if live and not self.gate(url, "GET"):
                return
            if url.path == "/__edit/events":
                return self.events()
            if url.path == "/__edit/status":
                return self.reply(200, {"nvim": not live and os.path.exists(SOCKET), "socket": SOCKET, "error": builder.error,
                                        "online": bool(live), "login": self.person.login if self.person else "",
                                        "branch": live[0].branch if live else ""})
            if url.path in ("/__rewrite", "/__rewrite/"):
                page = (SITE / "rewrite.html").read_text().replace("{FONTS}", build.FONTS).replace("{SIGN}", build.sign())
                return self.send_file(page.encode(), "text/html; charset=utf-8")
            if url.path in ("/__rewrite/rewrite.js", "/__rewrite/rewrite.css"):
                name = url.path.rsplit("/", 1)[1]
                return self.send_file(SITE / name, "text/javascript" if name.endswith(".js") else "text/css")
            if url.path == "/__rewrite/progress":
                return self.reply(200, rewrite.progress())
            if url.path == "/__rewrite/section":
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    return self.reply(200, section_view(q["file"], int(q["index"]), q.get("against", "original")))
                except (KeyError, ValueError, IndexError) as e:
                    return self.reply(400, {"error": str(e) or "no such section"})
            if url.path == "/__figure/source":
                try:
                    return self.reply(200, figure_view(parse_qs(url.query)["name"][0]))
                except (KeyError, IndexError):
                    return self.reply(404, {"error": "no figure by that name"})
            if url.path == "/__edit/source":
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    path = editable(q["file"])
                    if "key" in q:
                        return self.reply(200, {"text": get_key(path.read_text(), q["key"])})
                    first, last = map(int, q["lines"].split("-"))
                    return self.reply(200, {"text": read_lines(path, first, last)})
                except (KeyError, ValueError) as e:
                    return self.reply(400, {"error": str(e)})
            return super().do_GET()

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if live and not self.gate(url, "POST"):
                return
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError as e:
                return self.reply(400, {"error": str(e)})
            if live and url.path in SAVES:
                return self.save_online(url.path, data)
            if live and url.path == "/__edit/nvim":
                return self.reply(403, {"error": "There is no nvim on the server: the editor is online."})
            return self.dispatch(url.path, data)

        def dispatch(self, path: str, data: dict) -> None:
            """A POST, after signing in: the editing itself."""
            url = urlparse(path)
            if url.path.startswith("/__rewrite/"):
                return self.rewrite_post(url.path.removeprefix("/__rewrite/"), data)
            if url.path.startswith("/__figure/"):
                return self.figure_post(url.path.removeprefix("/__figure/"), data)
            if url.path == "/__edit/nvim" and str(data.get("file", "")).startswith("site/figures/"):
                try:
                    problem = nvim_jump(figures_edit.writable(data["file"]), int(data.get("line", 1)))
                except ValueError as e:
                    problem = str(e)
                return self.reply(409 if problem else 200, {"error": problem} if problem else {"ok": True})
            try:
                path = editable(data["file"])
            except (KeyError, ValueError) as e:
                return self.reply(400, {"error": str(e)})
            if url.path == "/__edit/save":
                text = path.read_text()
                try:
                    if "key" in data:
                        out = set_key(text, data["key"], data["old"], data["text"])
                    else:
                        first, last = map(int, data["lines"].split("-"))
                        out = replace_lines(text, first, last, data["old"], data["text"])
                except ValueError as e:
                    return self.reply(409 if "changed" in str(e) else 400, {"error": str(e)})
                if out != text:
                    path.write_text(out)
                    builder.rebuild(f"saved {data['file']}")
                return self.reply(200, {"ok": True, "version": builder.version, "error": builder.error})
            if url.path == "/__edit/nvim":
                problem = nvim_jump(path, int(data.get("line", 1)))
                return self.reply(409 if problem else 200, {"error": problem} if problem else {"ok": True})
            return self.reply(404, {"error": "no such action"})

        def figure_post(self, action: str, data: dict) -> None:
            try:
                if action == "save":  # the function: save it, redraw the figure, and rebuild behind
                    module = figures_edit.writable(data["file"])
                    first, last = map(int, data["lines"].split("-"))
                    text = module.read_text()
                    out = replace_lines(text, first, last, data["old"], data["text"])
                    if out != text:
                        module.write_text(out)
                        builder.seen[module] = module.stat().st_mtime  # drawn here: the watcher needn't redraw it
                    started = time.perf_counter()
                    problem = figures_edit.draw([data["name"]])
                    if not problem:
                        threading.Thread(target=builder.rebuild, args=(f"figure: drew {data['name']}",), daemon=True).start()
                    view = figure_view(data["name"]) if data["name"] in figures_edit.registry() else {}
                    return self.reply(200, {**view, "error": problem, "seconds": round(time.perf_counter() - started, 1)})
                chapter_path = chapter(data["file"].removeprefix("docs/"))
                if action == "move":
                    first, last = map(int, data["target"].split("-"))
                    text = chapter_path.read_text()
                    lines = text.split("\n")
                    marker = figures_edit.MARKER.match(lines[int(data["line"]) - 1]) if int(data["line"]) <= len(lines) else None
                    if not marker or marker.group(1) != data["name"]:
                        raise ValueError("the file changed since this page was built")
                    out = figures_edit.move(text, int(data["line"]), first, last, data["where"])
                    if out != text:
                        chapter_path.write_text(out)
                        builder.seen[chapter_path] = chapter_path.stat().st_mtime
                        builder.rebuild(f"figure: moved in {chapter_path.name}")
                    return self.reply(200, {"ok": True})
                if action == "new":
                    first, last = map(int, data["after"].split("-"))
                    name, module = figures_edit.create(chapter_path, first, last, data["name"], data.get("caption", ""))
                    for written in (chapter_path, module):
                        builder.seen[written] = written.stat().st_mtime
                    problem = figures_edit.draw([name])
                    builder.rebuild(f"figure: started {name}")
                    return self.reply(200, {"name": name, "file": module.relative_to(REPO).as_posix(), "error": problem})
            except (KeyError, ValueError) as e:
                return self.reply(409 if "changed" in str(e) else 400, {"error": str(e) or "no such figure"})
            return self.reply(404, {"error": "no such action"})

        def rewrite_post(self, action: str, data: dict) -> None:
            if action == "preview":
                return self.reply(200, {"html": preview(data.get("text", ""))})
            if action == "changes":
                return self.reply(200, {"html": rewrite.changes(data.get("old", ""), data.get("text", ""))})
            try:
                path = chapter(data["file"])
            except (KeyError, ValueError) as e:
                return self.reply(400, {"error": str(e)})
            if action == "done":
                rewrite.mark(data["file"], data["slug"], bool(data["done"]))
                return self.reply(200, {"ok": True})
            if action == "save":
                text = path.read_text()
                first, last = map(int, data["lines"].split("-"))
                before = rewrite.sections(text)
                try:
                    # The view edits paragraphs on one line: wrap what changed, keep what didn't.
                    out = replace_lines(text, first, last, data["old"], rewrite.rewrap(data["text"], data["old"]))
                except ValueError as e:
                    return self.reply(409 if "changed" in str(e) else 400, {"error": str(e)})
                after = rewrite.sections(out)
                moved = next((s for s in after if s.first == first), None)  # the section, as saved
                was = next((s for s in before if s.first == first), None)
                if moved and was:
                    rewrite.renamed(data["file"], was.slug, moved.slug)
                if out != text:  # the rewrite view goes on at once; the book rebuilds meanwhile
                    path.write_text(out)
                    threading.Thread(target=builder.rebuild, args=(f"rewrite: saved {data['file']}",), daemon=True).start()
                return self.reply(200, {"ok": True, "index": moved.index if moved else int(data.get("index", 0))})
            return self.reply(404, {"error": "no such action"})

        def events(self) -> None:
            """Server-sent events: the build's version now, then each new one."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            sent = None
            try:
                while True:
                    with builder.changed:
                        if sent == builder.version:
                            builder.changed.wait(timeout=15)
                    if sent != builder.version:
                        sent = builder.version
                        event = json.dumps({"version": sent, "reason": builder.reason})
                        self.wfile.write(f"event: version\ndata: {event}\n\n".encode())
                    else:
                        self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main() -> int:
    args = argparse.ArgumentParser(description="Edit the book on the page, or in nvim, with the page reloading.")
    args.add_argument("--port", type=int, default=8000)
    args.add_argument("--open", action="store_true", help="open the book in the browser")
    args.add_argument("--nvim", action="store_true", help=f"open nvim here, listening on {SOCKET}")
    args.add_argument("--online", action="store_true", help="sign-in, and every save a commit to main (site/online.py)")
    args.add_argument("--bind", default="127.0.0.1", help="the address to listen on (online, behind a proxy: 0.0.0.0)")
    opts = args.parse_args()

    live = None
    if opts.online:
        settings, everyone = online.from_env()
        git = online.Git(settings)
        git.sync()
        live = (settings, online.Guard(everyone), git)
        print(f"online: {len(everyone)} people can sign in; saves go to {settings.repo} {settings.branch}", flush=True)

    started = rewrite.STATE.exists()
    state = rewrite.load()
    if not started:
        print(f"the rewrite starts from {state['baseline'][:9]}: docs/rewrite.toml keeps it, and the progress", flush=True)
    builder = Builder()
    builder.redraws = not opts.online
    builder.rebuild("start")
    if builder.error:
        return 1
    try:
        server = ThreadingHTTPServer((opts.bind, opts.port), handler(builder, live))
    except OSError as e:
        sys.exit(f"port {opts.port}: {e.strerror}. Try --port {opts.port + 1}.")
    server.daemon_threads = True
    url = f"http://127.0.0.1:{opts.port}/"
    threading.Thread(target=builder.watch, daemon=True).start()
    if live:  # what others push shows up within a minute; the watcher rebuilds for it
        threading.Thread(target=live[2].follow, args=(60,), daemon=True).start()
        url = live[0].url + "/"
    print(f"the book, for editing: {url}  (Ctrl+C stops)", flush=True)
    if opts.open:
        webbrowser.open(url)
    try:
        if opts.nvim:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            if os.path.exists(SOCKET):
                os.remove(SOCKET)  # left by an nvim that didn't close cleanly
            subprocess.run(["nvim", "--listen", SOCKET, str(REPO / "docs")])
        else:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        for root in [builder.root, *builder.retired]:
            shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
