# 20. Building a transformer from ops

**Read:** the transformer ops in `LeanGrad/Tape.lean` (or `leangrad/tape.py`),
their VJPs in `Autodiff.lean`, their kernels (`gpu/kernels/rmsnorm.comp`,
`softmax.comp`, `rope.comp`, `embed.comp`, `cross_entropy.comp`, and `silu` in
`elementwise.comp`), then the model, `python/src/leangrad/transformer.py`, and
its training, `python/examples/transformer.py`.
**Run:** `cd python && uv run examples/transformer.py`

## The ops

| op | math | its VJP |
|---|---|---|
| `embed E ids` | row t = E[ids[t]] | `embedBack`: scatter-add g's rows into the rows they came from |
| `rmsnorm a` | x / √(mean(x²) + ε), per row | `rmsnormBack`: r·g − r³·x·(g·x)/n |
| `rope ±1 a` | rotate column pairs by position-dependent angles | `rope ∓1`: rotate back |
| `matmul`, `matmulNT` | q·kᵀ, p·v, projections | chapter 16 |
| `causalSoftmax a` | softmax over columns ≤ row | `softmaxBack`: s ⊙ (g − Σ g·s) |
| `silu a` | x·σ(x) | `siluBack`: g·σ(x)(1 + x(1 − σ(x))) |
| `crossEntropy logits ids` | −log softmax(row)[ids[t]] | `crossEntropyBack`: (softmax − onehot)·g |

Each has a CPU reference, a GPU kernel (row-wise ones use one workgroup per
row; `rows.glsl`), and a gradient check in `lake exe check` and in the Python
tests. The derivatives are hand-written ops, like `sigmoidBack`, rather than
compositions of smaller ops: one kernel each, and numerically safe.
Composing softmax from exp, sum and divide would overflow without the
max-subtraction trick.

## Build it: a model that copies

Before the full model, build the smallest one that shows what attention is for.
The task: read 8 random tokens, then the same 8 again. The first half can't be
predicted. The second half can, but only by looking back. Save as
`python/mine/copycat.py`:

```python
import sys
import numpy as np
from leangrad import Tape, cpu, grad

V, HALF, D = 8, 8, 32                            # alphabet, length of the pattern, width
T = 2 * HALF - 1

def build(attend):
    """One attention layer (or none) between an embedding and an output layer."""
    t = Tape()
    P = {name: t.param(name, shape) for name, shape in
         dict(E=(V, D), Q=(D, D), K=(D, D), V=(D, D), O=(D, V)).items() if attend or name in "EO"}
    x = t.embed(P["E"], t.input("ids", (T,)))    # [T, D]
    if attend:
        h = t.rmsnorm(x)
        q, k = t.rope(1.0, t.matmul(h, P["Q"])), t.rope(1.0, t.matmul(h, P["K"]))
        p = t.causal_softmax(t.scale(D ** -0.5, t.matmul_nt(q, k)))
        x = t.add(x, t.matmul(p, t.matmul(h, P["V"])))
    ce = t.cross_entropy(t.matmul(t.rmsnorm(x), P["O"]), t.input("targets", (T,)))
    return t, ce, t.scale(1 / T, t.sum(ce)), P

def batch(rng):
    pattern = rng.integers(0, V, HALF)
    seq = np.concatenate([pattern, pattern])     # 8 random tokens, then the same 8 again
    return {"ids": seq[:-1], "targets": seq[1:]}

def train(attend, update, steps=1500, per_step=8, seed=0):
    t, ce, loss, P = build(attend)
    grads = grad(t, loss, list(P.values()))
    rng = np.random.default_rng(seed)
    w = {name: rng.standard_normal(t.shape(v)) / np.sqrt(t.shape(v)[0]) for name, v in P.items()}
    for step in range(1, steps + 1):
        total = {name: 0.0 for name in w}
        for _ in range(per_step):
            out = cpu.run(t, {**w, **batch(rng)})
            for name, g in zip(P, grads):
                total[name] = total[name] + out[g] / per_step
        update(w, total, step)
    test = np.mean([cpu.run(t, {**w, **batch(rng)})[ce] for _ in range(200)], axis=0)
    return test[:HALF - 1].mean(), test[HALF - 1:].mean()

def descend(w, g, step, lr=0.5):
    for name in w:
        w[name] = w[name] - lr * g[name]

if __name__ == "__main__":
    print(f"uniform guess: {np.log(V):.2f}")
    for attend in (False, True):
        first, second = train(attend, descend)
        print(f"attention {str(attend):5}  random half {first:.2f}   repeated half {second:.2f}")
```

```
$ uv run mine/copycat.py
uniform guess: 2.08
attention False  random half 2.16   repeated half 2.16
attention True   random half 2.25   repeated half 0.20
```

Without attention the model is a bigram table, and it stays at the level of
guessing on both halves, in fact a little worse. With one attention layer it
still can't predict random tokens, of course, but the repeated half drops to
0.20 nats, a probability of about 0.8 for the right token. Nobody told it that
the pattern has length 8. It learned to look 7 positions back, which RoPE lets
it express, because the score depends on the distance.

Try other seeds before you believe a result like this. Over five seeds the
repeated half ended at 0.20, 0.90, 0.25, 0.21 and 0.90: always far below
guessing, but two of the runs got only part of the way in 1,500 steps.

A language model's ability to pick up a pattern from its prompt starts here: a
name from the first paragraph can come back in the third because attention can
fetch it.

## The full model

`transformer.py` builds a Llama/Qwen-shaped model from those ops: embedding;
then per block, RMSNorm → multi-head causal attention with RoPE → residual
add, and RMSNorm → SwiGLU feed-forward → residual add; then RMSNorm → output
layer → cross-entropy. One simplification: multi-head attention adds the
heads' projected outputs instead of concatenating them, which is the same
function without a concatenation op.

The default model: d = 64, 4 heads, 2 blocks, feed-forward 128, about 100k
parameters, on sequences of 128 characters. Its tape has 338 nodes, which the
planner turns into 296 dispatches on 97 dependency levels (so 96 barriers). The
four heads of a block land on the same levels and run side by side.

## The checks before training

1. **Whole-model gradient check** on a tiny configuration (d = 8, 1 block,
   6 tokens): every parameter entry, two forward passes each, against the
   tape's gradients. Expect about 1e-10.
2. **GPU against CPU** on the real configuration: loss and every gradient.
   Expect about 1e-7.

## Training

Adam on the host, the tape on the GPU, sequences of 128 characters drawn from
this repository's own docs and source (about 356,000 characters, 164 distinct,
when these results were measured), 8 sequences per step by gradient
accumulation, warmup then cosine decay, gradients clipped to norm 1.

## Results

`uv run examples/transformer.py`, 600 steps, about 25 seconds:

- Checks: whole-model gradient check 8.3e-11; the GPU (float32) against the
  CPU (float64) on the full model, max relative error 8.4e-8.
- The plan: 338 tape nodes become 296 dispatches with 96 barriers.
- Speed: 24,300 tokens/s for a whole training step (forward, backward, Adam).

| step | train loss | validation loss |
|---|---:|---:|
| 0 | | 5.597 |
| 100 | 2.766 | 3.293 |
| 200 | 2.651 | 3.081 |
| 300 | 2.525 | 2.819 |
| 400 | 2.528 | 2.869 |
| 500 | 2.423 | 2.561 |
| 600 | 2.409 | 2.713 |

The training text is this book, so every edit to the book changes these
numbers, and yours will differ. A rerun after the last edits to this chapter
moved the validation losses by less than 0.05.

Guessing uniformly over 164 characters costs ln 164 = 5.10 nats; the model ends
at 2.71 (perplexity 15 instead of 164), so it has learned real structure. Two
things to notice. The validation loss jumps by up to 0.15 between rows, and
each is an average over only 20 random windows, so don't read much into one
step. And it stays well above the training loss. That isn't only overfitting:
the validation text is the *last* 10% of the corpus, which is nearly all GLSL
kernels, while the model trained mostly on English prose and Lean. It is being
tested on a language it has hardly seen. Holding out every tenth block of 1,000
characters instead (exercise 5) brings the final validation loss from 2.68 to
2.43. A sample at temperature 0.8 shows the level: word-like fragments and code
punctuation, no meaning yet.

    -- Tach prot leation. For the mone the net on a a = thing i p

## Exercises

1. Add a learned gain to RMSNorm (Qwen has one): a [d] parameter multiplied
   into every row. You need a broadcast op (row vector to matrix) and its VJP
   (column sums).
2. Replace RoPE with learned position embeddings (a [T, d] parameter added
   to the embeddings). Compare validation loss.
3. Increase d to 128 and blocks to 4. What happens to tokens/s, and why
   (chapter 16's last point)?
4. Add dropout (exercise: what is its VJP?) and watch the train/validation gap.
5. Make the validation text fair: in `main`, hold out every tenth block of
   1,000 characters instead of the last 10%. Do you get our 2.43? How much of
   the gap between the two losses is left, and what is that part?
