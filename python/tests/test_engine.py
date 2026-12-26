"""The engine's checks, which double as exercise checkers: add an op to OPS and
it gets a gradient check and a GPU check for free.

    uv run --group test pytest                 # inside nix-shell, from python/
    LEANGRAD_DEVICE=1 uv run --group test pytest -k gpu   # on llvmpipe

GPU tests run on the direct Vulkan backend (`lake build tape_vk` first) and
are skipped when it can't be loaded.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from leangrad import Tape, cpu, grad
from leangrad.gradcheck import max_rel_err, numeric_grad

RNG = np.random.default_rng(0)


def op_tape(op: str) -> tuple[Tape, int, list[int], dict[str, np.ndarray]]:
    """A small tape whose loss reaches every parameter through `op`, and values
    for its leaves. The loss weights the op's output by a fixed random tensor,
    so no gradient vanishes by symmetry."""
    t = Tape()
    A, B = t.param("A", (5, 3)), t.param("B", (5, 3))
    u, v, s = t.param("u", (5,)), t.param("v", (3,)), t.param("s", ())
    M, N = t.param("M", (3, 4)), t.param("N", (4, 3))
    Q = t.param("Q", (4, 4))  # square, for the causal softmax
    R = t.param("R", (5, 4))  # an even number of columns, for rope
    E = t.param("E", (6, 3))  # an embedding table: 6 tokens, vectors of 3
    ids = t.input("ids", (5,))  # token ids: data, never differentiated
    out, params = {
        "add": lambda: (t.add(A, B), [A, B]),
        "sub": lambda: (t.sub(A, B), [A, B]),
        "mul": lambda: (t.mul(A, B), [A, B]),
        "scale": lambda: (t.scale(-1.5, A), [A]),
        "sigmoid": lambda: (t.sigmoid(A), [A]),
        "matvec": lambda: (t.matvec(A, v), [A, v]),
        "mattvec": lambda: (t.mattvec(A, u), [A, u]),
        "outer": lambda: (t.outer(u, v), [u, v]),
        "sum": lambda: (t.sum(A), [A]),
        "expand": lambda: (t.expand(s, (5, 3)), [s]),
        "matmul": lambda: (t.matmul(A, M), [A, M]),
        "matmul_nt": lambda: (t.matmul_nt(A, N), [A, N]),
        "matmul_tn": lambda: (t.matmul_tn(A, B), [A, B]),
        "silu": lambda: (t.silu(A), [A]),
        "rmsnorm": lambda: (t.rmsnorm(A), [A]),
        "causal_softmax": lambda: (t.causal_softmax(Q), [Q]),
        "rope": lambda: (t.rope(1.0, R), [R]),
        "embed": lambda: (t.embed(E, ids), [E]),
        "cross_entropy": lambda: (t.cross_entropy(t.matmul(A, M), ids), [A, M]),
    }[op]()
    r = t.input("r", t.shape(out))
    loss = t.sum(t.mul(out, r))
    env = {name: RNG.standard_normal(t.shape(leaf)) for name, leaf in
           [("A", A), ("B", B), ("u", u), ("v", v), ("s", s), ("M", M), ("N", N), ("Q", Q), ("R", R),
            ("E", E), ("r", r)]}
    env["ids"] = np.array([1, 3, 0, 2, 1])  # valid rows of E (6) and of the logits' 4 columns
    return t, loss, params, env


OPS = ["add", "sub", "mul", "scale", "sigmoid", "matvec", "mattvec", "outer", "sum", "expand",
       "matmul", "matmul_nt", "matmul_tn", "silu", "rmsnorm", "causal_softmax", "rope", "embed",
       "cross_entropy"]


@pytest.mark.parametrize("op", OPS)
def test_gradient(op: str) -> None:
    """Reverse mode agrees with central differences of the forward pass."""
    tape, loss, params, env = op_tape(op)
    grads = grad(tape, loss, params)
    vals = cpu.run(tape, env)
    for p, g in zip(params, grads):
        name = tape.nodes[p].name
        assert max_rel_err(vals[g], numeric_grad(tape, loss, env, name)) < 1e-7, name


def perceptron(B: int, n: int) -> tuple[Tape, int, list[int], dict[str, np.ndarray]]:
    t = Tape()
    X, y = t.input("X", (B, n)), t.input("y", (B,))
    w, b = t.param("w", (n,)), t.param("b", ())
    d = t.sub(t.sigmoid(t.add(t.matvec(X, w), t.expand(b, (B,)))), y)
    loss = t.scale(1 / B, t.sum(t.mul(d, d)))
    env = {"X": RNG.uniform(-1, 1, (B, n)), "y": RNG.uniform(0, 1, B), "w": RNG.uniform(-1, 1, n),
           "b": np.array(0.3)}
    return t, loss, [w, b], env


def test_fusion_finds_the_perceptron_region() -> None:
    from leangrad.gpu import fusion

    tape, loss, params = perceptron(64, 8)[:3]
    dw, db = grad(tape, loss, params)
    (g,) = fusion.find(tape, [loss, dw, db], subgroup_size=32)
    assert g.mattvec == dw and db in g.sums  # X is read once for both
    assert loss not in g.members  # the loss is a sum's scale, computed after the pass


def test_fusion_keeps_rows_that_are_outputs() -> None:
    """The fused kernel stores no rows: asking for one row-local node as an
    output must keep the region unfused."""
    from leangrad.gpu import fusion

    tape, loss, params = perceptron(64, 8)[:3]
    dw, db = grad(tape, loss, params)
    z = next(i for i, node in enumerate(tape.nodes) if node.op == "add")  # z = X.w + b
    assert fusion.find(tape, [loss, dw, db, z], subgroup_size=32) == []


def test_fusion_needs_rows_that_fit_in_registers() -> None:
    """A row lives in one subgroup's registers: 16 entries per lane at most."""
    from leangrad.gpu import fusion

    for n, fused in [(16 * 32, True), (16 * 32 + 1, False)]:
        tape, loss, params = perceptron(8, n)[:3]
        outputs = [loss, *grad(tape, loss, params)]
        assert bool(fusion.find(tape, outputs, subgroup_size=32)) == fused, n


@pytest.fixture(scope="module")
def gpu():
    try:
        from leangrad.gpu import vulkan
        return vulkan.Backend(int(os.environ.get("LEANGRAD_DEVICE", "0")))
    except Exception as e:  # no library, no GPU, or a browser (Pyodide), where loading it fails otherwise
        pytest.skip(f"no Vulkan backend: {e}")


@pytest.mark.parametrize("op", OPS)
def test_gpu_matches_cpu(gpu, op: str) -> None:
    """Every node the GPU computes (forward and backward) matches the f64 CPU."""
    from leangrad.gpu.backend import Compiled

    tape, loss, params, env = op_tape(op)
    outputs = [loss, *grad(tape, loss, params)]
    compiled = Compiled(gpu, tape, outputs)
    compiled.write(env)
    vals = cpu.run(tape, env)
    for v, got in zip(outputs, compiled.run()):
        assert max_rel_err(got, vals[v]) < 1e-5, tape.nodes[v]


@pytest.mark.parametrize("fuse", [False, True])
def test_gpu_perceptron(gpu, fuse: bool) -> None:
    from leangrad.gpu.backend import Compiled

    tape, loss, params, env = perceptron(300, 20)
    outputs = [loss, *grad(tape, loss, params)]
    compiled = Compiled(gpu, tape, outputs, fuse=fuse)
    assert len(compiled.plan.groups) == int(fuse)
    compiled.write(env)
    vals = cpu.run(tape, env)
    for v, got in zip(outputs, compiled.run()):
        assert max_rel_err(got, vals[v]) < 1e-5
