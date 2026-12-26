"""The book editor online (site/edit.py --online): sign in with a login and a
password, and every save is a commit to main.

The editor runs on a clone of the repository. Before each save it syncs the
clone with GitHub, so an edit is checked against the latest text and refused
if its lines changed there meanwhile; then it applies the edit, commits it
under the signed-in person's name and pushes it with the editor's deploy key
(a key that can write to this one repository). A push that lost a race with
another is retried once, from a fresh sync. Every minute the clone also takes
in what others pushed.

Settings, from the environment:
    EDITOR_USERS    who may sign in, one per line:  login:password-hash:Name <email>
                    (make a line with:  python site/online.py password)
    EDITOR_SSH_KEY  the deploy key's private key (or EDITOR_SSH_KEY_FILE, its path)
    EDITOR_URL      where the editor is, e.g. https://leangrad-edit.mansus.org
    EDITOR_REPO     owner/name on GitHub (default mansus-org/leangrad)
    EDITOR_BRANCH   the branch saves go to (default main)
    EDITOR_FETCH_URL, EDITOR_PUSH_URL   other remotes, for trying it out (a local
                    bare repository needs no key); default: GitHub, by HTTPS and SSH
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- people

def hash_password(password: str, salt: bytes | None = None) -> str:
    """scrypt, as text: scrypt$N$r$p$salt$hash (base64)."""
    salt = salt or secrets.token_bytes(16)
    n, r, p = 2 ** 15, 8, 1
    digest = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=64 * 1024 * 1024, dklen=32)
    return f"scrypt${n}${r}${p}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def check_password(password: str, stored: str) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        if kind != "scrypt":
            return False
        again = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                               maxmem=64 * 1024 * 1024, dklen=32)
        return hmac.compare_digest(again, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


@dataclass
class Person:
    login: str
    name: str
    email: str
    password: str = field(default="", repr=False)  # its hash

    @property
    def author(self) -> str:
        return f"{self.name} <{self.email}>"


def people(text: str) -> dict[str, Person]:
    """EDITOR_USERS: one person per line, login:password-hash:Name <email>."""
    found = {}
    for line in text.strip().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        login, hashed, author = line.strip().split(":", 2)
        name, _, email = author.partition("<")
        found[login] = Person(login, name.strip() or login, email.rstrip(">").strip() or f"{login}@users.noreply.github.com",
                              hashed)
    return found


class Guard:
    """Sign-ins: the people, their sessions (a random cookie value each, kept
    in memory: a restart signs everyone out), and a brake on guessing."""
    COOKIE = "leangrad_editor"
    LIFE = 14 * 24 * 3600
    TRIES, WINDOW = 5, 600  # five wrong passwords from one address lock it out for ten minutes

    def __init__(self, everyone: dict[str, Person]) -> None:
        self.everyone = everyone
        self.sessions: dict[str, tuple[str, float]] = {}
        self.misses: dict[str, list[float]] = {}
        self.lock = threading.Lock()

    def sign_in(self, login: str, password: str, address: str) -> str:
        """A session for the person, or PermissionError."""
        now = time.time()
        with self.lock:
            recent = [t for t in self.misses.get(address, []) if now - t < self.WINDOW]
            self.misses[address] = recent
            if len(recent) >= self.TRIES:
                raise PermissionError("Too many wrong passwords from here. Try again in ten minutes.")
        person = self.everyone.get(login)
        if not person or not check_password(password, person.password):
            with self.lock:
                self.misses.setdefault(address, []).append(now)
            time.sleep(1)  # slow guessing down
            raise PermissionError("That login and password don't match.")
        sid = secrets.token_urlsafe(32)
        with self.lock:
            self.misses.pop(address, None)
            self.sessions[sid] = (login, now)
        return sid

    def person(self, cookie_header: str | None) -> Person | None:
        for part in (cookie_header or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == self.COOKIE:
                with self.lock:
                    login, since = self.sessions.get(value, ("", 0))
                    if login in self.everyone and time.time() - since < self.LIFE:
                        return self.everyone[login]
                    self.sessions.pop(value, None)
        return None

    def sign_out(self, cookie_header: str | None) -> None:
        for part in (cookie_header or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == self.COOKIE:
                with self.lock:
                    self.sessions.pop(value, None)


# ---------------------------------------------------------------- git

@dataclass
class Settings:
    url: str
    repo: str = "mansus-org/leangrad"
    branch: str = "main"
    key: str = ""  # path of the deploy key's private key
    fetch_url: str = ""
    push_url: str = ""

    @property
    def fetch(self) -> str:
        return self.fetch_url or f"https://github.com/{self.repo}.git"

    @property
    def push(self) -> str:
        return self.push_url or f"git@github.com:{self.repo}.git"


def from_env() -> tuple[Settings, dict[str, Person]]:
    missing = [k for k in ("EDITOR_USERS", "EDITOR_URL") if not os.environ.get(k)]
    over_ssh = os.environ.get("EDITOR_PUSH_URL", "git@").startswith("git@")
    if over_ssh and not (os.environ.get("EDITOR_SSH_KEY") or os.environ.get("EDITOR_SSH_KEY_FILE")):
        missing.append("EDITOR_SSH_KEY")
    if missing:
        raise SystemExit(f"--online needs {', '.join(missing)} in the environment (see site/online.py)")
    key = os.environ.get("EDITOR_SSH_KEY_FILE", "")
    if not key and over_ssh:  # the key's text: write it where ssh will read it, readable by us alone
        fd, key = tempfile.mkstemp(prefix="editor-key-")
        os.write(fd, (os.environ["EDITOR_SSH_KEY"].strip() + "\n").encode())
        os.close(fd)
        os.chmod(key, 0o600)
    settings = Settings(os.environ["EDITOR_URL"].rstrip("/"), os.environ.get("EDITOR_REPO", "mansus-org/leangrad"),
                        os.environ.get("EDITOR_BRANCH", "main"), key,
                        os.environ.get("EDITOR_FETCH_URL", ""), os.environ.get("EDITOR_PUSH_URL", ""))
    return settings, people(os.environ["EDITOR_USERS"])


def github_host_keys() -> str:
    """GitHub's SSH host keys, as GitHub publishes them over HTTPS: what ssh checks github.com against."""
    with urllib.request.urlopen("https://api.github.com/meta", timeout=20) as response:
        keys = json.loads(response.read())["ssh_keys"]
    return "".join(f"github.com {k}\n" for k in keys)


class Git:
    """The editor's clone. Between saves it holds nothing uncommitted: each
    save starts from the branch as it is on GitHub, and ends pushed or undone."""

    def __init__(self, settings: Settings, root: Path = REPO, fetch: str | None = None, push: str | None = None) -> None:
        self.settings, self.root = settings, root
        self.fetch_from, self.push_to = fetch or settings.fetch, push or settings.push
        self.lock = threading.RLock()
        self.env = dict(os.environ)
        if settings.key and self.push_to.startswith("git@"):
            known = Path(tempfile.mkstemp(prefix="editor-known-hosts-")[1])
            known.write_text(github_host_keys())
            self.env["GIT_SSH_COMMAND"] = (f"ssh -i {settings.key} -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes "
                                           f"-o UserKnownHostsFile={known}")

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        done = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, timeout=120,
                              env=self.env)
        if check and done.returncode:
            out = (done.stderr or done.stdout).strip()
            raise RuntimeError(out.splitlines()[-1] if out else f"git {args[0]} failed")
        return done

    def sync(self) -> bool:
        """Take in the branch as it is on GitHub, dropping anything local. True if it moved."""
        with self.lock:
            before = self.run("rev-parse", "HEAD").stdout.strip()
            self.run("fetch", "--quiet", self.fetch_from, self.settings.branch)
            self.run("reset", "--quiet", "--hard", "FETCH_HEAD")
            self.run("clean", "--quiet", "-fd", "--", "docs", "site/figures")  # files a failed save left behind
            return self.run("rev-parse", "HEAD").stdout.strip() != before

    def changed(self) -> list[str]:
        return [line[3:] for line in self.run("status", "--porcelain", "--untracked-files=all").stdout.splitlines()
                if line.strip()]

    def save(self, message: str, person: Person) -> str:
        """Commit what changed, as `person`, and push it: the commit's short sha,
        or "" if nothing changed. RuntimeError("rejected: …") if the branch moved
        on GitHub since the sync; the commit is undone either way it fails."""
        with self.lock:
            files = self.changed()
            if not files:
                return ""
            self.run("add", "--all", "--", *files)
            self.run("-c", f"user.name={person.name}", "-c", f"user.email={person.email}", "commit", "--quiet",
                     "-m", f"{message}\n\nSaved by {person.login} in the book editor.")
            pushed = self.run("push", "--quiet", self.push_to, f"HEAD:{self.settings.branch}", check=False)
            if pushed.returncode:
                self.run("reset", "--quiet", "--hard", "HEAD~1")
                out = (pushed.stderr or pushed.stdout).strip()
                raise RuntimeError(("rejected: " if "rejected" in out or "fetch first" in out else "") +
                                   (out.splitlines()[-1] if out else "push failed"))
            return self.run("rev-parse", "--short", "HEAD").stdout.strip()

    def follow(self, every: float, then=lambda: None) -> None:
        """Forever: every `every` seconds, take in what others pushed."""
        while True:
            time.sleep(every)
            try:
                if self.sync():
                    then()
            except Exception as e:  # GitHub unreachable for a while: next time
                print(f"sync with GitHub failed: {e}", flush=True)


SIGN_IN = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in · The LeanGrad Book editor</title>
<link rel="stylesheet" href="{fonts}"><link rel="stylesheet" href="/style.css"></head>
<body><main id="main" style="padding-top: 10vh">
<h1 class="title">The book editor</h1>
<p>Edit the LeanGrad book on the page. Every save is a commit to <code>{branch}</code> of
<a href="https://github.com/{repo}">{repo}</a>, under your name, and the website follows within minutes.</p>
{problem}
<form method="post" action="/__auth/login" style="display: grid; gap: 12px; max-width: 22rem; margin-top: 24px">
<label style="display: grid; gap: 4px; font-weight: 700">Login<input name="login" autocomplete="username" required
 style="font: inherit; padding: 8px; border: 1px solid var(--ink); background: var(--paper); color: var(--ink)"></label>
<label style="display: grid; gap: 4px; font-weight: 700">Password<input name="password" type="password" autocomplete="current-password" required
 style="font: inherit; padding: 8px; border: 1px solid var(--ink); background: var(--paper); color: var(--ink)"></label>
<button type="submit" class="btn btn--primary">Sign in</button>
</form>
</main></body></html>
"""


def main() -> int:
    """python site/online.py password: a line for EDITOR_USERS."""
    if sys.argv[1:2] != ["password"]:
        print(__doc__)
        return 1
    login = input("Login: ").strip()
    author = input("Name and email for your commits (Name <email>): ").strip()
    password = getpass.getpass("Password (12 characters or more): ")
    if len(password) < 12 or password != getpass.getpass("Again: "):
        sys.exit("The passwords differ, or the password is shorter than 12 characters.")
    print(f"{login}:{hash_password(password)}:{author}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
