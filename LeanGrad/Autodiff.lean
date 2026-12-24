module

public import LeanGrad.Tape

-- Chapter 5 (docs/05-reverse-mode.md): reverse mode is a tape transformation.
--
-- WHAT A GRADIENT IS, FROM SCRATCH
--
-- Training a model means changing its parameters (the `param` leaves) to make
-- one number, the loss L, smaller. The gradient ∂L/∂w answers: "if I nudge
-- each entry of w a little, how much does L change?". It has the same shape
-- as w, and moving w a small step against it (w ← w − lr · ∂L/∂w, "gradient
-- descent") lowers L.
--
-- The chain rule does all the work. For a scalar example
--
--     z = w · x        L = z²
--
-- we have ∂L/∂z = 2z and ∂z/∂w = x, so ∂L/∂w = ∂L/∂z · ∂z/∂w = 2z · x.
-- Notice the order: we first found ∂L/∂z (the node closest to L), then
-- pushed it one step back through `z = w · x`. That is reverse mode: start at
-- the loss and walk the computation backwards, one node at a time.
--
-- NAMES USED BELOW
--
--   adjoint of a node     ∂L/∂(that node's value), a tensor with the node's
--                         shape. We write it ḡ or g. The loss's own adjoint is 1.
--   VJP                   "vector-Jacobian product": given the adjoint g of a
--                         node's output, the amount each of its arguments'
--                         adjoints must grow. For y = matvec A x that is
--                         x̄ += Aᵀ·g. (The "Jacobian" is the matrix of all
--                         partial derivatives ∂y_i/∂x_j; we never build it,
--                         we only multiply by it.)
--
-- THE KEY IDEA OF THIS FILE
--
-- `grad` does not compute any numbers. It walks the tape backwards and
-- APPENDS new nodes that will compute the gradient when the tape is run.
-- The backward pass is just more tape, so every executor (CPU, GPU, fused or
-- not) runs it like any other nodes, and every optimization of the forward
-- pass applies to it too. JAX's `grad` works the same way.
--
-- Two details carry the whole algorithm:
--   `+=`     a node read in several places gets the sum of its readers'
--            contributions (the multivariate chain rule)
--   `needs`  only nodes on a path to a parameter get an adjoint: no gradient
--            is computed for the data
-- Python twin: python/src/leangrad/autodiff.py.

public section

namespace LeanGrad

/-- The vector-Jacobian product of node `i` (computing `op`), given the adjoint
`g` of its output: the contribution to each argument's adjoint, built as new
nodes. Arguments for which `want` is false get no contribution.

The result is a list of pairs (argument, node holding its contribution).
Each case is one row of the table in docs/05-reverse-mode.md:

* `add a b`: y = a + b, so a small change in a changes y by the same amount:
  both arguments receive g unchanged.
* `sub a b`: y = a − b: a receives g, b receives −g.
* `mul a b`: y = a ⊙ b, so ∂y/∂a = b: a receives g ⊙ b, and b receives g ⊙ a.
* `scale c a`: a receives c · g.
* `sigmoid a`: a receives g ⊙ σ'(a) = g ⊙ s ⊙ (1 − s), where s = σ(a) is the
  value node `i` already computed, so the backward pass reuses it.
* `matvec A x`: y_i = Σ_j A_ij x_j, so A receives g ⊗ x (the outer product)
  and x receives Aᵀ·g.
* `sum a`: every entry of a contributed with weight 1, so each gets g (a
  scalar) copied out: expand. And `expand` is the reverse: summing.
-/
def vjp (want : Var → Bool) (i : Var) (op : Op) (g : Var) : Trace (List (Var × Var)) := do
  -- `give a contribution`: if `a` needs a gradient, build the contribution's
  -- nodes and pair them with `a`; otherwise build nothing at all.
  let give (a : Var) (contribution : Trace Var) : Trace (List (Var × Var)) := do
    if want a then return [(a, ← contribution)] else return []
  match op with
  | .input _ | .param _ | .fill _ => return []  -- leaves have no arguments
  | .add a b => return (← give a (pure g)) ++ (← give b (pure g))
  | .sub a b => return (← give a (pure g)) ++ (← give b (scale (-1) g))
  | .mul a b => return (← give a (mul g b)) ++ (← give b (mul g a))
  | .scale c a => give a (scale c g)
  | .sigmoid a => give a (sigmoidBack i g)  -- node i already holds σ(a)
  | .matvec A x => return (← give A (outer g x)) ++ (← give x (matTvec A g))
  | .matTvec A y => return (← give A (outer y g)) ++ (← give y (matvec A g))
  | .outer u v => return (← give u (matvec g v)) ++ (← give v (matTvec g u))
  | .sum a => give a (do expand g (← shapeOf a))
  | .expand a => give a (sum g)
  -- Matrix products: each one's VJPs are the other two (chapter 16).
  -- C = A·B: Ā = G·Bᵀ, B̄ = Aᵀ·G.
  | .matmul A B => return (← give A (matmulNT g B)) ++ (← give B (matmulTN A g))
  -- C = A·Bᵀ: Ā = G·B, B̄ = Gᵀ·A.
  | .matmulNT A B => return (← give A (matmul g B)) ++ (← give B (matmulTN g A))
  -- C = Aᵀ·B: Ā = B·Gᵀ, B̄ = A·G.
  | .matmulTN A B => return (← give A (matmulNT B g)) ++ (← give B (matmul A g))
  -- Transformer ops (chapter 20). Their derivatives are hand-written ops,
  -- like sigmoidBack: one kernel each instead of a chain of small ones.
  | .silu a => give a (siluBack a g)
  | .rmsnorm a => give a (rmsnormBack a g)
  | .causalSoftmax a => give a (softmaxBack i g)  -- node i already holds the softmax
  | .rope c a => give a (rope (-c) g)            -- undo the rotation
  -- `ids` are token numbers, not something to differentiate: only the table
  -- (and the logits) get gradients.
  | .embed E ids => give E (do embedBack ids g ((← shapeOf E).headD 0))
  | .crossEntropy logits ids => give logits (crossEntropyBack logits ids g)
  -- Differentiating a VJP op itself would be needed to take a gradient of a
  -- gradient (second derivatives). Exercise 6 in docs/05-reverse-mode.md.
  | .sigmoidBack .. | .siluBack .. | .rmsnormBack .. | .softmaxBack .. | .embedBack ..
  | .crossEntropyBack .. => throw s!"{op.label}: second derivatives are not supported"

/-- Append the backward pass of the scalar `loss` to the tape. Returns the node
holding ∂loss/∂w for each `w` in `wrt` (zeros if `w` doesn't reach the loss).

Example: for the perceptron, `grad loss #[w, b]` appends about nine nodes and
returns the ids of the two that will hold ∂L/∂w and ∂L/∂b. -/
def grad (loss : Var) (wrt : Array Var) : Trace (Array Var) := do
  if (← shapeOf loss) != [] then throw "grad: the loss must be a scalar"
  let fwd ← get  -- the forward tape, as it is before we append anything
  -- Step 1, `needs`: only nodes that depend on some `wrt` variable need an
  -- adjoint. One forward sweep decides it: a node needs one if it IS a `wrt`
  -- variable, or reads a node that needs one. The data X never does, so its
  -- (huge) gradient is never built.
  let mut needs : Array Bool := #[]
  for node in fwd do
    needs := needs.push (wrt.contains needs.size || node.op.args.any (needs[·]!))
  -- Step 2, the backward sweep. adj[i]: the node holding ∂loss/∂(node i),
  -- once anything has flowed into it (`none` until then).
  let mut adj : Array (Option Var) := Array.replicate fwd.size none
  adj := adj.set! loss (some (← fill 1.0 []))  -- ∂loss/∂loss = 1
  -- Nodes after `loss` can't affect it, so start at `loss` and go down to 0.
  -- Going in reverse order guarantees a node's adjoint is complete (every
  -- reader, which has a higher index, already contributed) before we use it.
  for i in (List.range (loss + 1)).reverse do
    let some g := adj[i]! | continue  -- nothing flowed into node i: skip it
    for (a, contribution) in ← vjp (needs[·]!) i fwd[i]!.op g do
      -- `+=`: a node read in several places sums the gradient of every read.
      -- The first contribution is used as is; later ones get an `add` node.
      let total ← match adj[a]! with
        | none => pure contribution
        | some prev => add prev contribution
      adj := adj.set! a (some total)
  -- Step 3: report each requested gradient. A parameter the loss never reads
  -- has gradient zero, which we build explicitly so the caller always gets a node.
  wrt.mapM fun w => do
    match adj[w]? with
    | some (some g) => pure g
    | _ => fill 0.0 (← shapeOf w)

end LeanGrad

end
