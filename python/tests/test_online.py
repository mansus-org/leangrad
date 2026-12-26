"""The book editor online (site/online.py): sign-in by login and password,
and each save a commit pushed to the branch, tried here against local bare
repositories instead of GitHub.

    uv run --group site --group test pytest tests/test_online.py
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import online  # noqa: E402

FELIPE = online.Person("felipe", "Felipe V", "felipe@example.org", online.hash_password("correct horse battery"))


def test_passwords():
    stored = online.hash_password("correct horse battery")
    assert stored.startswith("scrypt$") and online.check_password("correct horse battery", stored)
    assert not online.check_password("correct horse batterY", stored)
    assert not online.check_password("anything", "not a hash")
    assert online.hash_password("same") != online.hash_password("same")  # salted


def test_who_may_sign_in():
    everyone = online.people(f"# a comment\nfelipe:{FELIPE.password}:Felipe V <felipe@example.org>\nana:{FELIPE.password}:\n")
    assert everyone["felipe"].author == "Felipe V <felipe@example.org>"
    assert everyone["ana"].name == "ana" and everyone["ana"].email == "ana@users.noreply.github.com"


def test_signing_in_and_the_brake_on_guessing(monkeypatch):
    monkeypatch.setattr(online.time, "sleep", lambda s: None)
    guard = online.Guard({"felipe": FELIPE})
    sid = guard.sign_in("felipe", "correct horse battery", "1.2.3.4")
    assert guard.person(f"other=1; {guard.COOKIE}={sid}") is FELIPE
    assert guard.person(f"{guard.COOKIE}=forged") is None
    for _ in range(guard.TRIES):
        with pytest.raises(PermissionError, match="match"):
            guard.sign_in("felipe", "wrong", "5.6.7.8")
    with pytest.raises(PermissionError, match="Too many"):
        guard.sign_in("felipe", "correct horse battery", "5.6.7.8")  # locked out, even with the right password
    assert guard.sign_in("felipe", "correct horse battery", "1.2.3.4")  # another address isn't
    guard.sign_out(f"{guard.COOKIE}={sid}")
    assert guard.person(f"{guard.COOKIE}={sid}") is None


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """A bare 'GitHub', the editor's clone of it, and someone else's clone."""
    seed = tmp_path / "seed"
    (seed / "docs").mkdir(parents=True)
    (seed / "docs" / "01-a.md").write_text("# 1. A\n\nOne.\n")
    git(tmp_path, "init", "-q", "-b", "main", str(seed))
    git(seed, "add", ".")
    git(seed, "-c", "user.name=Seed", "-c", "user.email=s@x", "commit", "-q", "-m", "seed")
    origin = tmp_path / "origin.git"
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(origin), str(other))
    settings = online.Settings("http://editor.test", branch="main")
    return online.Git(settings, root=work, fetch=str(origin), push=str(origin)), origin, other


def test_a_save_is_a_commit_on_the_branch(repos):
    g, origin, _ = repos
    (g.root / "docs" / "01-a.md").write_text("# 1. A\n\nOne, rewritten.\n")
    sha = g.save("Edit docs/01-a.md, lines 3-3", FELIPE)
    assert sha and git(origin, "log", "-1", "--format=%h %an <%ae> %s", "main") == f"{sha} Felipe V <felipe@example.org> Edit docs/01-a.md, lines 3-3"
    assert "Saved by felipe in the book editor." in git(origin, "log", "-1", "--format=%b", "main")
    assert g.save("nothing", FELIPE) == ""  # nothing changed: no commit


def test_someone_pushed_first(repos):
    g, origin, other = repos
    (other / "docs" / "01-a.md").write_text("# 1. A\n\nOne, by someone else.\n")
    git(other, "-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qam", "theirs")
    git(other, "push", "-q", "origin", "main")
    (g.root / "docs" / "02-b.md").write_text("# 2. B\n")
    with pytest.raises(RuntimeError, match="rejected"):
        g.save("Start chapter 2", FELIPE)
    assert git(g.root, "log", "-1", "--format=%s") == "seed"  # our commit undone
    assert g.sync()  # take theirs in: the clone moved
    assert (g.root / "docs" / "01-a.md").read_text().endswith("by someone else.\n")
    assert not (g.root / "docs" / "02-b.md").exists()  # what was left behind is gone
    (g.root / "docs" / "02-b.md").write_text("# 2. B\n")
    assert g.save("Start chapter 2", FELIPE)  # and now it goes through
    assert git(origin, "log", "-2", "--format=%s", "main").split("\n") == ["Start chapter 2", "theirs"]


def test_commit_messages():
    pytest.importorskip("markdown_it")
    import edit
    assert edit.commit_message("/__edit/save", {"file": "docs/01-a.md", "lines": "3-4"}, {}) == "Edit docs/01-a.md, lines 3-4"
    assert edit.commit_message("/__edit/save", {"file": "site/text.toml", "key": "book.title"}, {}) == "Edit site/text.toml: book.title"
    assert edit.commit_message("/__rewrite/save", {"file": "28-x.md", "old": "## Results\n\nText"}, {}) == "Rewrite docs/28-x.md: Results"
    assert edit.commit_message("/__rewrite/save", {"file": "28-x.md", "old": "Opening text"}, {}) == "Rewrite docs/28-x.md: the opening"
    assert edit.commit_message("/__figure/new", {"file": "docs/01-a.md"}, {"name": "c01-new"}) == "Start figure c01-new in docs/01-a.md"
