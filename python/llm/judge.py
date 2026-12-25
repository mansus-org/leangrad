"""Chapter 27: a verifier for Python code. It runs a model's function against unit tests.

The code a model writes is untrusted: it may loop forever, eat memory, delete
files, or (once a reward depends on it) game the tests. So each attempt runs in
its own process, inside bubblewrap (from the Nix shell): the file system is
read-only, /tmp is private, there is no network, and the process can't outlive
its time limit. Inside, the candidate's own output goes nowhere, so printing
"passed" earns nothing; a test that compares with == also checks that both
sides are made of Python's own types (or collections'), so an object whose __eq__ always says
True earns nothing either. That stops accidents and the common tricks, not a
determined attacker who reads the harness's memory (chapter 27 says more).

    judge(response, tests) -> one bool per test
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)

CHILD = r'''
import ast, json, os, resource, sys
job = json.loads(sys.stdin.read())
resource.setrlimit(resource.RLIMIT_CPU, (job["seconds"], job["seconds"]))
resource.setrlimit(resource.RLIMIT_AS, (job["memory"], job["memory"]))
report = os.fdopen(os.dup(1), "w")
quiet = os.open(os.devnull, os.O_WRONLY)
os.dup2(quiet, 1)
os.dup2(quiet, 2)

def plain(v):
    if type(v) in (bool, int, float, complex, str, bytes, type(None)):
        return True
    if type(v).__module__ not in ("builtins", "collections"):
        return False
    if isinstance(v, dict):
        return all(plain(k) and plain(x) for k, x in v.items())
    return isinstance(v, (list, tuple, set, frozenset)) and all(plain(x) for x in v)

def check(test, env):
    node = ast.parse(test).body[0]
    t = getattr(node, "test", None)
    if isinstance(node, ast.Assert) and isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
        left, right = (eval(compile(ast.Expression(x), "<test>", "eval"), env) for x in (t.left, t.comparators[0]))
        return plain(left) and plain(right) and left == right
    exec(test, env)
    return True

env = {"__name__": "candidate"}
try:
    exec(job["code"], env)
    loaded = True
except BaseException:
    loaded = False
results = []
for test in job["tests"]:
    try:
        results.append(loaded and check(test, env))
    except BaseException:
        results.append(False)
report.write(json.dumps(results))
report.flush()
'''

SANDBOX = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
           "--chdir", "/tmp", "--unshare-all", "--die-with-parent", "--new-session"]


def extract(response: str) -> str | None:
    """The code of the last ```python block in a response, or None if it has none."""
    blocks = FENCE.findall(response)
    return blocks[-1] if blocks else None


def run_tests(code: str, tests: list[str], timeout: float = 5.0, memory: int = 2 << 30) -> list[bool]:
    """Run `code`, then each test (an assert statement), in a fresh sandboxed process.
    A crash, a timeout or a missing report fails every test."""
    try:
        job = {"code": code, "tests": tests, "seconds": int(timeout) + 1, "memory": memory}
        done = subprocess.run([*SANDBOX, sys.executable, "-I", "-c", CHILD], input=json.dumps(job),
                              capture_output=True, text=True, timeout=timeout)
        results = json.loads(done.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return [False] * len(tests)
    if not (isinstance(results, list) and len(results) == len(tests) and all(r is True or r is False for r in results)):
        return [False] * len(tests)
    return results


def judge(response: str, tests: list[str], setup: str = "") -> list[bool]:
    """One bool per test for the code in a model's response; all False if it wrote no code block."""
    code = extract(response)
    return [False] * len(tests) if code is None else run_tests(code + "\n" + setup, tests)


def judge_all(jobs: list[tuple[str, list[str], str]], workers: int = 8) -> list[list[bool]]:
    """judge() over many (response, tests, setup) at once: each job is a process of its own."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda job: judge(*job), jobs))
