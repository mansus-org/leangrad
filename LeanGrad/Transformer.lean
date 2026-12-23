module

public import LeanGrad.Tape

-- Chapter 20 (docs/20-building-a-transformer.md): a small transformer language model, as
-- a tape. Twin of python/src/leangrad/transformer.py: the same parameters, in
-- the same order, and the same nodes, so both languages build identical tapes.
--
--     x = embed(E, ids)                         [T, d]  one vector per token
--     repeat `layers` times:
--         x = x + attention(rmsnorm(x))         tokens look at earlier tokens
--         x = x + feedforward(rmsnorm(x))       each token transformed alone
--     logits = rmsnorm(x) · W_out               [T, V]  a score per next token
--     loss = mean over t of crossEntropy(logits[t], targets[t])
--
-- Attention, one head (dh = d / heads columns):
--     q = rope(h·Wq), k = rope(h·Wk), v = h·Wv
--     weights = causalSoftmax(q·kᵀ / √dh)       token t's weights over tokens 0..t
--     head = (weights · v) · Wo
-- Multi-head attention is the sum of the heads. Feed-forward (SwiGLU):
-- (silu(h·W1) ⊙ (h·W3)) · W2. Chapter 19 (docs/19-the-transformer.md) explains each piece.

public section

namespace LeanGrad.Transformer

structure Config where
  /-- V: how many different tokens. -/
  vocab : Nat
  /-- d: the width of the residual stream. -/
  dim : Nat := 64
  heads : Nat := 4
  layers : Nat := 2
  /-- The feed-forward layer's hidden size. -/
  hidden : Nat := 128

def Config.headDim (c : Config) : Nat := c.dim / c.heads

/-- Every parameter's name and shape, in a fixed order (the order of the
`param` nodes on the tape). -/
def shapes (c : Config) : Array (String × Shape) := Id.run do
  let (d, dh, f) := (c.dim, c.headDim, c.hidden)
  let mut out := #[("embed", [c.vocab, d])]
  for layer in [0:c.layers] do
    for head in [0:c.heads] do
      for w in ["q", "k", "v"] do
        out := out.push (s!"l{layer}.h{head}.{w}", [d, dh])
      out := out.push (s!"l{layer}.h{head}.o", [dh, d])
    out := out.push (s!"l{layer}.w1", [d, f])
    out := out.push (s!"l{layer}.w3", [d, f])
    out := out.push (s!"l{layer}.w2", [f, d])
  return out.push ("out", [d, c.vocab])

/-- Record the model for sequences of `length` tokens. Leaves: inputs "ids"
(the tokens) and "targets" (the next token at each position), and one param
per entry of `shapes`. Returns the logits, the loss, and the params by name. -/
def build (c : Config) (length : Nat) : Trace (Var × Var × Array (String × Var)) := do
  let mut p : Array (String × Var) := #[]
  for (name, shape) in shapes c do
    p := p.push (name, ← param name shape)
  let get (name : String) : Var := ((p.find? (·.1 == name)).map (·.2)).getD 0
  let ids ← input "ids" [length]
  let targets ← input "targets" [length]
  let qkScale := 1 / Float.sqrt c.headDim.toFloat  -- keeps scores near unit size
  let mut x ← embed (get "embed") ids
  for layer in [0:c.layers] do
    -- Attention: every token gathers information from the tokens before it.
    let h ← rmsnorm x
    let mut attn : Option Var := none
    for head in [0:c.heads] do
      let w (name : String) := get s!"l{layer}.h{head}.{name}"
      let q ← rope 1 (← matmul h (w "q"))
      let k ← rope 1 (← matmul h (w "k"))
      let v ← matmul h (w "v")
      let weights ← causalSoftmax (← scale qkScale (← matmulNT q k))
      let out ← matmul (← matmul weights v) (w "o")
      attn := some (← match attn with
        | none => pure out
        | some a => add a out)
    x ← add x (attn.getD x)
    -- Feed-forward (SwiGLU): every token on its own.
    let h ← rmsnorm x
    let gate ← silu (← matmul h (get s!"l{layer}.w1"))
    let up ← matmul h (get s!"l{layer}.w3")
    x ← add x (← matmul (← mul gate up) (get s!"l{layer}.w2"))
  let logits ← matmul (← rmsnorm x) (get "out")
  let loss ← scale (1 / length.toFloat) (← sum (← crossEntropy logits targets))
  return (logits, loss, p)

end LeanGrad.Transformer

end
