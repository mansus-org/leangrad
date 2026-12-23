"""Chapter 4 (docs/04-the-tape.md): a computation is data. Twin of LeanGrad/Tape.lean.

WHAT THIS FILE IS FOR. To compute gradients automatically (autodiff.py), a
program needs the computation itself as a value it can walk over, not just its
result. This file defines that value, the *tape*, and the methods that build one.

WORDS USED BELOW
  tensor   an n-dimensional array of numbers (here: numpy arrays). A scalar has
           0 dimensions, a vector 1, a matrix 2. Stored row-major: matrix entry
           (i, j) of an m x n matrix is at flat index i * n + j.
  shape    the tuple of a tensor's dimensions: () scalar, (n,) vector, (m, n) matrix.
  op       an operation on tensors: add two of them, multiply matrices, ...
  node     one step of the computation: an op plus the nodes it reads.
  tape     the list of nodes, in the order they are computed.

A tape (a Wengert list, or SSA form: every value is assigned exactly once)
names each node's arguments by the *index* of an earlier node. The perceptron's
tape starts like this (`%4` means "the value of node 4"):

    %0 = input X : [256, 16]       a 256 x 16 matrix, fed in from outside
    %2 = param w : [16]            a vector the training will adjust
    %4 = matvec %0 %2 : [256]      z0 = X.w
    %6 = add %4 %5 : [256]         z = X.w + b

Three things follow: the index IS the node's identity (a node read twice is one
value read twice, and its gradient adds up both uses); nodes only refer to
earlier nodes, so evaluating them in list order is always valid; and ops work
on whole tensors, so the tape stays short and each node becomes one GPU kernel.

Builders check shapes once, so every executor (cpu.py, gpu/) can trust them.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

Var = int  # a node id: the index of an earlier node on the tape
Shape = tuple[int, ...]  # row-major; () is a scalar

# Constants shared by every executor (the CPU interpreter, the GPU kernels, Lean).
RMS_EPS = 1e-5  # rmsnorm's epsilon: keeps an all-zero row from dividing by zero
ROPE_BASE = 10000.0  # RoPE: pair p of row t turns by t * ROPE_BASE ** (-2p / cols)


@dataclass(frozen=True)
class Node:
    """One step of the computation. `op` names the operation (and, for computed
    nodes, the GPU kernel that runs it); `args` are the nodes it reads."""

    op: str
    args: tuple[Var, ...]
    shape: Shape
    name: str | None = None  # input / param: the name its value is fed in by
    c: float = 0.0  # a constant: fill's value, scale's factor, rope's direction

    @property
    def numel(self) -> int:
        """Number of entries (1 for a scalar: the product of no numbers is 1)."""
        return prod(self.shape)

    def __str__(self) -> str:
        label = {"input": f"input {self.name}", "param": f"param {self.name}",
                 "fill": f"fill {self.c}", "scale": f"scale {self.c}",
                 "rope": f"rope {self.c}"}.get(self.op, self.op)
        return " ".join([label, *(f"%{a}" for a in self.args)])


class Tape:
    """A computation being recorded. Each builder method appends one node and
    returns its index; build a model by calling them in order:

        t = Tape()
        X = t.input("X", (B, n))
        w = t.param("w", (n,))
        z = t.matvec(X, w)
    """

    def __init__(self) -> None:
        self.nodes: list[Node] = []

    def pretty(self) -> str:
        """One line per node: `%i = op args : shape`."""
        return "\n".join(f"%{i} = {n} : {list(n.shape)}" for i, n in enumerate(self.nodes))

    def _emit(self, op: str, args: tuple[Var, ...], shape: Shape, **kw) -> Var:
        self.nodes.append(Node(op, args, shape, **kw))
        return len(self.nodes) - 1

    def shape(self, v: Var) -> Shape:
        return self.nodes[v].shape

    def _same(self, what: str, a: Var, b: Var) -> Shape:
        """The common shape of a and b; an error if they differ."""
        if self.shape(a) != self.shape(b):
            raise ValueError(f"{what}: incompatible shapes {self.shape(a)} and {self.shape(b)}")
        return self.shape(a)

    def _matrix(self, what: str, a: Var) -> Shape:
        """The shape of a, which must be a matrix."""
        if len(self.shape(a)) != 2:
            raise ValueError(f"{what}: expected a matrix, got {self.shape(a)}")
        return self.shape(a)

    # Leaves: their values come from outside, by name, before each run.
    # `input` is data (never differentiated); `param` is trained, so it gets a gradient.

    def input(self, name: str, shape: Shape) -> Var:
        return self._emit("input", (), tuple(shape), name=name)

    def param(self, name: str, shape: Shape) -> Var:
        return self._emit("param", (), tuple(shape), name=name)

    def fill(self, c: float, shape: Shape) -> Var:
        """Every entry is c."""
        return self._emit("fill", (), tuple(shape), c=c)

    # Element-wise ops: entry k of the result depends only on entry k of the arguments.

    def add(self, a: Var, b: Var) -> Var:
        return self._emit("add", (a, b), self._same("add", a, b))

    def sub(self, a: Var, b: Var) -> Var:
        return self._emit("sub", (a, b), self._same("sub", a, b))

    def mul(self, a: Var, b: Var) -> Var:
        """Entry by entry (not a matrix product)."""
        return self._emit("mul", (a, b), self._same("mul", a, b))

    def scale(self, c: float, a: Var) -> Var:
        return self._emit("scale", (a,), self.shape(a), c=c)

    def sigmoid(self, a: Var) -> Var:
        """1 / (1 + exp(-a)): squashes any number into (0, 1)."""
        return self._emit("sigmoid", (a,), self.shape(a))

    def sigmoid_back(self, s: Var, g: Var) -> Var:
        """g * s * (1 - s), where s = sigmoid(x): the VJP of sigmoid."""
        return self._emit("sigmoid_back", (s, g), self._same("sigmoid_back", s, g))

    # Linear algebra on vectors.

    def matvec(self, A: Var, x: Var) -> Var:
        """[m, n] . [n] -> [m]: y_i = sum_j A_ij x_j."""
        match self.shape(A), self.shape(x):
            case (m, n), (k,) if n == k:
                return self._emit("matvec", (A, x), (m,))
        raise ValueError(f"matvec: incompatible shapes {self.shape(A)} and {self.shape(x)}")

    def mattvec(self, A: Var, y: Var) -> Var:
        """[m, n]^T . [m] -> [n]: x_j = sum_i A_ij y_i (matvec's backward pass needs it)."""
        match self.shape(A), self.shape(y):
            case (m, n), (k,) if m == k:
                return self._emit("mattvec", (A, y), (n,))
        raise ValueError(f"mattvec: incompatible shapes {self.shape(A)} and {self.shape(y)}")

    def outer(self, u: Var, v: Var) -> Var:
        """[m] (x) [n] -> [m, n]: M_ij = u_i v_j."""
        match self.shape(u), self.shape(v):
            case (m,), (n,):
                return self._emit("outer", (u, v), (m, n))
        raise ValueError(f"outer: incompatible shapes {self.shape(u)} and {self.shape(v)}")

    # Reductions and broadcasts.

    def sum(self, a: Var) -> Var:
        """The sum of every entry, whatever the shape: a scalar."""
        return self._emit("sum", (a,), ())

    def expand(self, a: Var, shape: Shape) -> Var:
        """A scalar copied into every entry of a tensor of the given shape (broadcast)."""
        if self.shape(a) != ():
            raise ValueError(f"expand: expected a scalar, got {self.shape(a)}")
        return self._emit("expand", (a,), tuple(shape))

    # Matrix products (chapter 16). Each one's backward pass needs the other two,
    # so all three are ops: no separate transpose needed.

    def matmul(self, A: Var, B: Var) -> Var:
        """[m, k] . [k, n] -> [m, n]: C_ij = sum_r A_ir B_rj."""
        match self.shape(A), self.shape(B):
            case (m, k), (k2, n) if k == k2:
                return self._emit("matmul", (A, B), (m, n))
        raise ValueError(f"matmul: incompatible shapes {self.shape(A)} and {self.shape(B)}")

    def matmul_nt(self, A: Var, B: Var) -> Var:
        """A . B^T for A : [m, k], B : [n, k] -> [m, n]: rows of A against rows of B
        (attention scores: queries against keys)."""
        match self.shape(A), self.shape(B):
            case (m, k), (n, k2) if k == k2:
                return self._emit("matmul_nt", (A, B), (m, n))
        raise ValueError(f"matmul_nt: incompatible shapes {self.shape(A)} and {self.shape(B)}")

    def matmul_tn(self, A: Var, B: Var) -> Var:
        """A^T . B for A : [k, m], B : [k, n] -> [m, n]: columns of A against columns of B."""
        match self.shape(A), self.shape(B):
            case (k, m), (k2, n) if k == k2:
                return self._emit("matmul_tn", (A, B), (m, n))
        raise ValueError(f"matmul_tn: incompatible shapes {self.shape(A)} and {self.shape(B)}")

    # Transformer ops (chapter 20), on [rows, cols] matrices, row by row: in a
    # transformer, row t is token t of the sequence.

    def silu(self, a: Var) -> Var:
        """x * sigmoid(x): the activation of SwiGLU feed-forward layers."""
        return self._emit("silu", (a,), self.shape(a))

    def silu_back(self, a: Var, g: Var) -> Var:
        """g * silu'(a): the VJP of silu."""
        return self._emit("silu_back", (a, g), self._same("silu_back", a, g))

    def rmsnorm(self, a: Var) -> Var:
        """Each row divided by its root mean square: x / sqrt(mean(x^2) + eps)."""
        return self._emit("rmsnorm", (a,), self._matrix("rmsnorm", a))

    def rmsnorm_back(self, a: Var, g: Var) -> Var:
        self._matrix("rmsnorm_back", a)
        return self._emit("rmsnorm_back", (a, g), self._same("rmsnorm_back", a, g))

    def causal_softmax(self, a: Var) -> Var:
        """Row i: softmax over columns j <= i, 0 for j > i (attention weights)."""
        return self._emit("causal_softmax", (a,), self._matrix("causal_softmax", a))

    def softmax_back(self, s: Var, g: Var) -> Var:
        """s * (g - sum_j g_j s_j) per row, s = the softmax: its VJP."""
        self._matrix("softmax_back", s)
        return self._emit("softmax_back", (s, g), self._same("softmax_back", s, g))

    def rope(self, sign: float, a: Var) -> Var:
        """Rotary position embedding: rotate the column pairs of row t by angles
        proportional to t. sign = -1 rotates back (which is its own VJP)."""
        m, n = self._matrix("rope", a)
        if n % 2:
            raise ValueError(f"rope: needs an even number of columns, got {n}")
        return self._emit("rope", (a,), (m, n), c=sign)

    def embed(self, E: Var, ids: Var) -> Var:
        """Row t of the result is row ids[t] of the table E : [V, d] (token -> vector)."""
        match self.shape(E), self.shape(ids):
            case (_, d), (t,):
                return self._emit("embed", (E, ids), (t, d))
        raise ValueError(f"embed: incompatible shapes {self.shape(E)} and {self.shape(ids)}")

    def embed_back(self, ids: Var, g: Var, rows: int) -> Var:
        """The VJP of embed for a table of `rows` rows: row v = sum of g's rows t with ids[t] = v."""
        match self.shape(ids), self.shape(g):
            case (t,), (t2, d) if t == t2:
                return self._emit("embed_back", (ids, g), (rows, d))
        raise ValueError(f"embed_back: incompatible shapes {self.shape(ids)} and {self.shape(g)}")

    def cross_entropy(self, logits: Var, ids: Var) -> Var:
        """Per row t of logits : [T, V]: -log softmax(row)[ids[t]], the language-model loss."""
        match self.shape(logits), self.shape(ids):
            case (t, _), (t2,) if t == t2:
                return self._emit("cross_entropy", (logits, ids), (t,))
        raise ValueError(f"cross_entropy: incompatible shapes {self.shape(logits)} and {self.shape(ids)}")

    def cross_entropy_back(self, logits: Var, ids: Var, g: Var) -> Var:
        """(softmax(row) - onehot(ids[t])) * g[t]: the VJP of cross_entropy."""
        self._same("cross_entropy_back", ids, g)
        return self._emit("cross_entropy_back", (logits, ids, g), self.shape(logits))
