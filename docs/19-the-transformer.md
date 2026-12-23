# 19. The transformer

Almost every current LLM is a stack of **transformer blocks** (Vaswani et al.,
2017) around a **residual stream**: a [T, d] matrix with one row per token
position. Each block *adds* its output to the stream rather than replacing it,
which lets gradients flow through deep stacks unchanged.

    x = embed(tokens)
    for each block:
        x = x + attention(rmsnorm(x))
        x = x + feedforward(rmsnorm(x))
    logits = rmsnorm(x) · W_out

The full-size version, built from tape ops, is `build` in [`LeanGrad/Transformer.lean`](../LeanGrad/Transformer.lean)
and in [`python/src/leangrad/transformer.py`](../python/src/leangrad/transformer.py). Chapter 20 reads it.

<!-- figure: block | One transformer block. Each sub-layer reads a normalized copy of the residual stream and adds its result back, so the stream itself only ever gets additions. -->

**RMSNorm** divides each row by its root mean square, so every token's
vector has about the same size going into each sub-layer. Without it, sizes
drift from layer to layer and training becomes unstable.

**Attention** is how tokens use each other. Each token's vector is projected
three ways:

- a **query** q ("what am I looking for"),
- a **key** k ("what do I contain"),
- a **value** v ("what I'll pass on").

Token t's attention weights are softmax(q_t · k_j / √d_h) over the tokens j,
and its output is the weighted average of their values. The
√d_h keeps the dot products near unit size. A **causal mask** sets the weights
for j > t to zero, so a token can only look at itself and the past: the model
is trained to predict the future, so it must not see it.

<!-- figure: attention | Real attention weights of the trained tiny model (last layer, first head) on the text “the tape is data”. Row t shows how the character at position t spreads its attention over positions 0 to t: the stronger the colour, the more weight. The empty triangle above the diagonal is the causal mask. -->

**Multi-head** attention runs several smaller attentions (4 heads of 16
columns here) side by side, each free to look for different things, and adds
their projected outputs.

## Build it: attention by hand

Fifteen lines of numpy are enough for one head. Save as `python/mine/attend.py`:

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(x, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv             # [T, d] each
    scores = q @ k.T / np.sqrt(k.shape[1])       # [T, T]: row t, token t's score for every token
    future = np.triu(np.ones_like(scores), 1) == 1
    p = softmax(np.where(future, -np.inf, scores))
    return p @ v, p

def rotate(x, position, speed=0.3):
    """RoPE in one plane: turn the 2-vector x by an angle that grows with its position."""
    c, s = np.cos(position * speed), np.sin(position * speed)
    return np.array([c * x[0] - s * x[1], s * x[0] + c * x[1]])

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 8))              # 5 tokens, 8 numbers each
    Ws = [rng.standard_normal((8, 8)) for _ in range(3)]
    out, p = attention(x, *Ws)
    print(p)
    print("row sums", p.sum(axis=1))

    changed = x.copy()
    changed[3] = rng.standard_normal(8)          # another token at position 3
    out2, _ = attention(changed, *Ws)
    print("outputs that changed", abs(out2 - out).max(axis=1) > 0)

    q, k = rng.standard_normal(2), rng.standard_normal(2)
    for a, b in ((2, 0), (7, 5), (102, 100), (7, 4)):
        print(f"query at {a}, key at {b}: {rotate(q, a) @ rotate(k, b):.4f}")
```

```
$ uv run mine/attend.py
[[1.   0.   0.   0.   0.  ]
 [1.   0.   0.   0.   0.  ]
 [0.9  0.05 0.06 0.   0.  ]
 [0.4  0.1  0.49 0.02 0.  ]
 [0.83 0.   0.05 0.   0.12]]
row sums [1. 1. 1. 1. 1.]
outputs that changed [False False False  True  True]
query at 2, key at 0: 0.8630
query at 7, key at 5: 0.8630
query at 102, key at 100: 0.8630
query at 7, key at 4: 0.5287
```

- Each row is a set of weights that sum to 1. The first token can only look at
  itself.
- The mask puts −∞ into the scores *before* the softmax, so the future gets
  exactly 0 and the rest still sums to 1. Zeroing the weights afterwards would
  not do that.
- We replaced token 3, and the outputs for tokens 0 to 2 didn't change at all.
  This is what "causal" buys. One pass over a sequence trains T predictions at
  once, none of which can cheat. It is also what makes the cache of chapter 22
  possible.
- The last four lines are the next idea.

**Positions.** Dot products don't know where tokens are. **RoPE** (rotary
position embedding) rotates each query and key by an angle proportional to its
position. Rotate q by the angle aθ and k by bθ, and their dot product depends
only on the difference (a − b)·θ, because turning both by the same amount changes
nothing. Its gradient is simply the opposite rotation (`rope.comp`).

One angle isn't enough. A fast one tells neighbours apart but comes round again
after a few tokens; a slow one doesn't repeat but hardly sees one step. So the
columns are taken in pairs, and pair i gets its own speed:

    θ_i = 10,000^(−2i / d_h)       for i = 0, 1, …, d_h/2 − 1

The first pair turns by one radian per token and the last ones hardly move, like
the hands of a clock: seconds for the detail, hours for the overview.

In the output above, a query and key two apart give 0.8630 whether they are at
the start or at position 102. Move them one further apart and the number
changes.

**The feed-forward layer** transforms each token on its own. Modern models use
**SwiGLU**: (silu(x·W1) ⊙ (x·W3))·W2, where silu(x) = x·σ(x) is a smooth gate.

**Costs.** For a model with N parameters, a forward pass costs about 2N
FLOPs per token (a multiply and an add per weight), and training about 6N:
the forward pass plus a backward pass that needs two matrix products for each
one in the forward. Attention adds a term that grows with sequence length.

In LeanGrad every one of these is an op with a hand-written VJP, a CPU
reference and a GPU kernel, and each is gradient-checked. The whole tiny
model is also gradient-checked end to end (chapter 20).

## Attention is a soft dictionary

A dictionary in Python compares your key with the stored keys, finds the *one*
that is equal, and returns its value. Attention compares your query with *all*
keys, and returns a mixture of the values, weighted by how well each key fits.
If one key fits far better than the rest, the mixture is that value and you have
the ordinary dictionary back.

Why soft? Because "the best match" has no slope. Nudge a key and the best match
stays the same, so the gradient is 0 almost everywhere, until it jumps. With a
softmax every key has some influence on the result, and gradient descent can
find out which should have more. The same trade as the sigmoid in place of a
step (chapter 1).

And it explains why q, k and v are three different projections. What a token is
looking for, what it can be found by, and what it hands over are three different
things. A closing bracket looks for an opening one, not for another closing one.

## Why divide by √d_h?

Take a query and a key whose entries are independent with average 0 and variance
1. Each product q_i·k_i has variance 1, and the variances of d independent terms
add. So q·k has variance d, and a typical size of √d. The longer the vectors,
the larger the scores, though nothing about the *match* has changed. Softmax
cares about size. Save as `python/mine/scale.py`:

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
print("    d   spread of q·k   largest weight   ... after dividing by √d")
for d in (4, 64, 1024):
    q = rng.standard_normal((2000, d))
    k = rng.standard_normal((2000, 16, d))       # 16 keys for each query
    scores = np.einsum("nd,njd->nj", q, k)
    raw, scaled = softmax(scores).max(axis=1), softmax(scores / np.sqrt(d)).max(axis=1)
    print(f"{d:5} {scores.std():15.1f} {raw.mean():16.2f} {scaled.mean():14.2f}")
```

```
$ uv run mine/scale.py
    d   spread of q·k   largest weight   ... after dividing by √d
    4             2.0             0.43           0.24
   64             8.0             0.84           0.25
 1024            32.0             0.96           0.25
```

These are random keys, so no key deserves attention. Yet with d = 1,024, one of the 16 gets 96% of the weight on average. Then the softmax is flat at both ends, its
gradient (s ⊙ (g − Σ g·s), chapter 20) is close to 0, and the layer can't learn
its way out. Dividing by √d brings the spread back to 1 for every width, and the
model starts undecided.

## Why add instead of replace?

`x = x + f(x)` looks like a detail. It is what makes deep networks trainable at
all. Take a stack of random layers, and measure how much gradient arrives at the
bottom. Save as `python/mine/depth.py`:

```python
import numpy as np
from leangrad import Tape, cpu, grad

T, D = 4, 32

def first_gradient(layers, residual, seed):
    """The size of the gradient that reaches the input of a stack of random layers."""
    rng = np.random.default_rng(seed)
    t = Tape()
    x = first = t.param("x", (T, D))
    env = {"x": rng.standard_normal((T, D)), "target": rng.standard_normal((T, D))}
    for i in range(layers):
        env[f"W{i}"] = rng.standard_normal((D, D)) / np.sqrt(D)
        out = t.silu(t.matmul(x, t.param(f"W{i}", (D, D))))
        x = t.add(x, out) if residual else out
        if residual:
            env[f"W{i}"] /= np.sqrt(layers)      # many small steps instead of a few large ones
    loss = t.sum(t.mul(x, t.input("target", (T, D))))
    (g,) = grad(t, loss, [first])
    return np.linalg.norm(cpu.run(t, env)[g])

print("layers     plain   residual")
for layers in (1, 2, 4, 8, 16, 32):
    plain, residual = (np.median([first_gradient(layers, r, s) for s in range(5)]) for r in (False, True))
    print(f"{layers:6} {plain:9.2g} {residual:10.2g}")
```

```
$ uv run mine/depth.py
layers     plain   residual
     1       6.7         14
     2       3.4         13
     4      0.92         13
     8     0.059         13
    16   0.00018         13
    32   2.8e-09         13
```

In the plain stack, the chain rule multiplies one matrix per layer. Here each layer about halves the gradient, so 32 layers leave less than a
billionth of it, and the first layers don't learn. Start with larger weights, and it explodes
instead. A product of many factors has no safe middle.

With the addition, each layer's derivative is the identity plus something:

    ∂(x + f(x)) / ∂x  =  I + ∂f/∂x

Multiply many of these out, and one of the terms is just I · I · I …: a path
from the loss to every layer that nothing on the way can weaken. (The program also
starts deeper stacks with smaller weights, so that the sum of all the additions
doesn't grow with depth. GPT-2 did the same.) The network starts out as nearly
the identity, and each block learns a correction.

Read the stream the other way, and it is a shared notebook. Every block reads
all that was written before and adds its own lines. Block 7 can use what block 2
wrote without blocks 3 to 6 having to pass it on.

## Why a stack of blocks?

Count what a layer can do. Attention moves information *between* tokens; it
makes averages, so it can't compute much. The feed-forward layer computes, but
on each token alone. Alternate them and each block can work on what the
previous one gathered. The bigram model of chapter 17 is this architecture with
0 blocks: nothing moves between tokens, so all it can use is the current one.
The next chapter measures exactly this difference.

And the parallelism, in the terms of chapter 9: every row of every matrix here
can be computed at the same time, for all tokens. The span depends on the
number of blocks, but hardly on the length of the text. Older networks that
read one token after another had a span as long as the text.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-19).

- **P1.** Three tokens with one attention head. The scores, one row per token, are
  (7, 2, 9), (ln 3, 0, 5) and (0, ln 2, 0). Apply the causal mask and the softmax
  by hand. The values are 4, 8 and 0: what comes out for each token?
- **P2.** How many scores does the mask leave for T tokens? What happens to that
  number if the text gets twice as long?
- **I1.** Check P1 with numpy. `np.tril` makes the mask.

## Exercises

1. In `attend.py`, multiply the scores by 10 before the softmax. What happens
   to the rows? What does that do to the gradient, and what is √d_h protecting?
2. Remove the mask. Which outputs change when token 3 does?
3. Give two tokens the same vector, without RoPE. Show that attention can't
   tell in which order the earlier ones came: swap tokens 0 and 1 and compare
   the outputs at token 4.
4. Count the parameters of the tiny model (d = 64, 4 heads, 2 blocks,
   feed-forward 128, 164 tokens) by hand. `shapes` in `transformer.py` has the
   answer.

## Further reading

- Vaswani et al., "Attention is all you need", NeurIPS 2017. <https://arxiv.org/abs/1706.03762>
- He, Zhang, Ren and Sun, "Deep residual learning for image recognition", CVPR 2016. Residual connections. <https://arxiv.org/abs/1512.03385>
- Zhang and Sennrich, "Root mean square layer normalization", NeurIPS 2019. <https://arxiv.org/abs/1910.07467>
- Xiong et al., "On layer normalization in the transformer architecture", ICML 2020. Why normalizing before each sub-layer trains better. <https://arxiv.org/abs/2002.04745>
- Su et al., "RoFormer: enhanced transformer with rotary position embedding", 2021. RoPE. <https://arxiv.org/abs/2104.09864>
- Shazeer, "GLU variants improve transformer", 2020. SwiGLU. <https://arxiv.org/abs/2002.05202>
- Elfwing, Uchibe and Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning", 2018. SiLU. <https://arxiv.org/abs/1702.03118>
- Kaplan et al., "Scaling laws for neural language models", 2020. Section 2.1 counts the 2N and 6N FLOPs per token. <https://arxiv.org/abs/2001.08361>
- Yang, Kautz and Hatamizadeh, "Gated delta networks: improving Mamba2 with delta rule", 2024. The linear attention that Qwen3.5 mixes with ordinary attention. <https://arxiv.org/abs/2412.06464>
- Rush, "The Annotated Transformer": the paper, line by line, with code. <https://nlp.seas.harvard.edu/annotated-transformer/>
- Karpathy, nanoGPT: a small, complete GPT training codebase. <https://github.com/karpathy/nanoGPT>
