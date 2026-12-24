"""Chapter 5 (docs/05-reverse-mode.md): reverse mode is a tape transformation.
Twin of LeanGrad/Autodiff.lean; it emits exactly the nodes the Lean version emits.

WHAT A GRADIENT IS. Training changes the parameters to make one number, the
loss L, smaller. The gradient dL/dw says how much L changes when each entry of
w is nudged; it has w's shape, and stepping against it (w <- w - lr * dL/dw,
"gradient descent") lowers L. The chain rule does the work: for z = w*x and
L = z^2, dL/dw = dL/dz * dz/dw = 2z * x. Note the order: first dL/dz (the node
closest to L), then one step back through z = w*x. That is reverse mode: start
at the loss and walk the computation backwards, one node at a time.

NAMES
  adjoint of a node   dL/d(that node), a tensor with the node's shape. The
                      loss's own adjoint is 1.
  VJP                 "vector-Jacobian product": given the adjoint g of a node's
                      output, how much each argument's adjoint grows. For
                      y = matvec(A, x) that is  x_bar += A^T g.  The Jacobian
                      (all partial derivatives) is never built.

`grad` computes nothing itself. It walks the tape backwards and APPENDS nodes
that compute the gradient when the tape runs: the backward pass is more tape,
so every executor (CPU, GPU, fused or not) runs it like any other nodes.

Two details carry the whole algorithm:
    +=      a node read in several places gets the sum of its readers'
            contributions (the multivariate chain rule)
    needs   only nodes on a path to a parameter get an adjoint: no gradient
            is computed for the data
"""

from __future__ import annotations

from collections.abc import Callable

from .tape import Node, Tape, Var


def vjp(t: Tape, want: list[bool], i: Var, node: Node, g: Var) -> list[tuple[Var, Var]]:
    """The contributions of node i (output adjoint g) to its arguments'
    adjoints, as new nodes: a list of (argument, contribution node). Arguments
    for which `want` is false get none. One row of the table in
    docs/05-reverse-mode.md per case."""
    out: list[tuple[Var, Var]] = []

    def give(a: Var, contribution: Callable[[], Var]) -> None:
        # Build the contribution's nodes only if `a` needs a gradient at all.
        if want[a]:
            out.append((a, contribution()))

    a = node.args
    match node.op:
        case "input" | "param" | "fill":
            pass  # leaves read nothing
        case "add":  # y = a + b: both get g
            give(a[0], lambda: g)
            give(a[1], lambda: g)
        case "sub":  # y = a - b: a gets g, b gets -g
            give(a[0], lambda: g)
            give(a[1], lambda: t.scale(-1.0, g))
        case "mul":  # y = a * b: a gets g * b, b gets g * a
            give(a[0], lambda: t.mul(g, a[1]))
            give(a[1], lambda: t.mul(g, a[0]))
        case "scale":
            give(a[0], lambda: t.scale(node.c, g))
        case "sigmoid":
            give(a[0], lambda: t.sigmoid_back(i, g))  # node i already holds sigmoid(a)
        case "matvec":
            give(a[0], lambda: t.outer(g, a[1]))
            give(a[1], lambda: t.mattvec(a[0], g))
        case "mattvec":
            give(a[0], lambda: t.outer(a[1], g))
            give(a[1], lambda: t.matvec(a[0], g))
        case "outer":
            give(a[0], lambda: t.matvec(g, a[1]))
            give(a[1], lambda: t.mattvec(g, a[0]))
        case "sum":  # every entry counted once: each gets g, copied out
            give(a[0], lambda: t.expand(g, t.shape(a[0])))
        case "expand":  # the reverse of sum
            give(a[0], lambda: t.sum(g))
        # Matrix products: each one's VJPs are the other two (chapter 16).
        case "matmul":  # C = A B:     A_bar = G B^T,  B_bar = A^T G
            give(a[0], lambda: t.matmul_nt(g, a[1]))
            give(a[1], lambda: t.matmul_tn(a[0], g))
        case "matmul_nt":  # C = A B^T:  A_bar = G B,  B_bar = G^T A
            give(a[0], lambda: t.matmul(g, a[1]))
            give(a[1], lambda: t.matmul_tn(g, a[0]))
        case "matmul_tn":  # C = A^T B:  A_bar = B G^T,  B_bar = A G
            give(a[0], lambda: t.matmul_nt(a[1], g))
            give(a[1], lambda: t.matmul(a[0], g))
        # Transformer ops: hand-written VJP ops, one kernel each (chapter 20).
        case "silu":
            give(a[0], lambda: t.silu_back(a[0], g))
        case "rmsnorm":
            give(a[0], lambda: t.rmsnorm_back(a[0], g))
        case "causal_softmax":
            give(a[0], lambda: t.softmax_back(i, g))  # node i already holds the softmax
        case "rope":
            give(a[0], lambda: t.rope(-node.c, g))  # undo the rotation
        case "embed":  # ids are token numbers: only the table gets a gradient
            give(a[0], lambda: t.embed_back(a[1], g, t.shape(a[0])[0]))
        case "cross_entropy":
            give(a[0], lambda: t.cross_entropy_back(a[0], a[1], g))
        case op:  # the VJP ops themselves: that would be a second derivative
            raise NotImplementedError(f"{op}: second derivatives are not supported")
    return out


def grad(t: Tape, loss: Var, wrt: list[Var]) -> list[Var]:
    """Append the backward pass of the scalar `loss` to the tape; return the
    node holding d loss / d w for each w in `wrt` (zeros if w doesn't reach the loss)."""
    if t.shape(loss) != ():
        raise ValueError("grad: the loss must be a scalar")
    fwd = list(t.nodes)  # the forward tape, before we append anything
    # Step 1, `needs`: a node needs an adjoint if it IS a `wrt` variable or reads
    # one that does. The data X never does, so its (huge) gradient is never built.
    needs: list[bool] = []
    for i, node in enumerate(fwd):
        needs.append(i in wrt or any(needs[a] for a in node.args))
    # Step 2, the backward sweep. adj[i]: the node holding d loss / d (node i),
    # once anything flowed into it. Reverse order guarantees a node's adjoint is
    # complete (all its readers, which come later, contributed) before it's used.
    adj: list[Var | None] = [None] * len(fwd)
    adj[loss] = t.fill(1.0, ())  # d loss / d loss = 1
    for i in reversed(range(loss + 1)):
        g = adj[i]
        if g is None:
            continue  # nothing flowed into node i
        for a, contribution in vjp(t, needs, i, fwd[i], g):
            # `+=`: a node read in several places sums the gradient of every read.
            prev = adj[a]
            adj[a] = contribution if prev is None else t.add(prev, contribution)
    # Step 3: a parameter the loss never reads has gradient zero, built explicitly.
    return [g if (g := adj[w]) is not None else t.fill(0.0, t.shape(w)) for w in wrt]
