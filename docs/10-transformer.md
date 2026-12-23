# 10. Transformers from ops

**Read:** the transformer ops in `LeanGrad/Tape.lean` (or `leangrad/tape.py`),
their VJPs in `Autodiff.lean`, their kernels (`gpu/kernels/rmsnorm.comp`,
`softmax.comp`, `rope.comp`, `embed.comp`, `cross_entropy.comp`, and `silu` in
`elementwise.comp`), then the model, `python/src/leangrad/transformer.py`, and
its training, `python/examples/transformer.py`.
**Run:** `cd python && uv run examples/transformer.py`

Chapters 11 and 12 of [the book](book.md) explain tokens, softmax,
cross-entropy and the architecture. This lesson is about building it.

## The ops

| op | math | its VJP |
|---|---|---|
| `embed E ids` | row t = E[ids[t]] | `embedBack`: scatter-add g's rows into the rows they came from |
| `rmsnorm a` | x / √(mean(x²) + ε), per row | `rmsnormBack`: r·g − r³·x·(g·x)/n |
| `rope ±1 a` | rotate column pairs by position-dependent angles | `rope ∓1`: rotate back |
| `matmul`, `matmulNT` | q·kᵀ, p·v, projections | lesson 9 |
| `causalSoftmax a` | softmax over columns ≤ row | `softmaxBack`: s ⊙ (g − Σ g·s) |
| `silu a` | x·σ(x) | `siluBack`: g·σ(x)(1 + x(1 − σ(x))) |
| `crossEntropy logits ids` | −log softmax(row)[ids[t]] | `crossEntropyBack`: (softmax − onehot)·g |

Each has a CPU reference, a GPU kernel (row-wise ones use one workgroup per
row; `rows.glsl`), and a gradient check in `lake exe check` and in the Python
tests. The derivatives are hand-written ops, like `sigmoidBack`, rather than
compositions of smaller ops: one kernel each, and numerically safe.
Composing softmax from exp, sum and divide would overflow without the
max-subtraction trick.

## The model

`transformer.py` builds a Llama/Qwen-shaped model from those ops: embedding;
then per block, RMSNorm → multi-head causal attention with RoPE → residual
add, and RMSNorm → SwiGLU feed-forward → residual add; then RMSNorm → output
layer → cross-entropy. One simplification: multi-head attention adds the
heads' projected outputs instead of concatenating them, which is the same
function without a concatenation op.

The default model: d = 64, 4 heads, 2 blocks, feed-forward 128, about 100k
parameters, on sequences of 128 characters. Its tape has 338 nodes, which the
planner turns into 296 dispatches on 97 dependency levels (so 96 barriers). The four heads of a
block land on the same levels and run side by side.

## The checks before training

1. **Whole-model gradient check** on a tiny configuration (d = 8, 1 block,
   6 tokens): every parameter entry, two forward passes each, against the
   tape's gradients. Expect about 1e-10.
2. **GPU against CPU** on the real configuration: loss and every gradient.
   Expect about 1e-7.

## Training

Adam on the host, the tape on the GPU, sequences of 128 characters drawn from
this repository's own docs and source (234k characters, 155 distinct, when
these results were measured; it grows with the docs), 8
sequences per step by gradient accumulation, warmup then cosine decay,
gradients clipped to norm 1.

## Results

`uv run examples/transformer.py`, 600 steps, about 25 seconds:

- Checks: whole-model gradient check 8.3e-11; the GPU (float32) against the
  CPU (float64) on the full model, max relative error 6.6e-8.
- The plan: 338 tape nodes become 296 dispatches with 96 barriers.
- Speed: 24,400 tokens/s for a whole training step (forward, backward, Adam).

| step | train loss | validation loss |
|---|---:|---:|
| 0 | | 5.467 |
| 100 | 2.926 | 2.962 |
| 200 | 2.550 | 2.855 |
| 300 | 2.503 | 2.719 |
| 400 | 2.270 | 2.452 |
| 500 | 2.032 | 2.469 |
| 600 | 2.136 | 2.455 |

Guessing uniformly over 155 characters costs ln 155 = 5.04 nats; the model
ends at 2.46 (perplexity 11.7 instead of 155), so it has learned real
structure. After step 400 the validation loss stops improving while the
training loss keeps moving: more steps, more data or a bigger model is the
next experiment. A sample at temperature 0.8 shows the level: word-like
fragments and code punctuation, no meaning yet.

    - Lecoles by sue, the der is clan tape4 and y an reLe (x + + runcpenter

## Exercises

1. Add a learned gain to RMSNorm (Qwen has one): a [d] parameter multiplied
   into every row. You need a broadcast op (row vector to matrix) and its VJP
   (column sums).
2. Replace RoPE with learned position embeddings (a [T, d] parameter added
   to the embeddings). Compare validation loss.
3. Increase d to 128 and blocks to 4. What happens to tokens/s, and why
   (lesson 9's last point)?
4. Add dropout (exercise: what is its VJP?) and watch the train/validation gap.
