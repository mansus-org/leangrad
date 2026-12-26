# 19. The transformer

Almost every current LLM is a stack of **transformer blocks** (Vaswani et al.,
2017) built around a **residual stream**: a [T, d] matrix with one row per
token position, for T tokens of d numbers each. Each block *adds* its output to
the stream instead of replacing it, which lets gradients flow through deep
stacks unchanged, and the whole architecture fits in five lines:

    x = embed(tokens)
    for each block:
        x = x + attention(rmsnorm(x))
        x = x + feedforward(rmsnorm(x))
    logits = rmsnorm(x) · W_out

The embedding of chapter 18 gives x its shape, [T, d], and every block keeps
it. W_out is [d, V] for a vocabulary of V tokens, so the logits are [T, V]: at
each position, one score for every possible next token.

The full-size version, built from tape ops, is `build` in [`LeanGrad/Transformer.lean`](../LeanGrad/Transformer.lean)
and in [`python/src/leangrad/transformer.py`](../python/src/leangrad/transformer.py). Chapter 20 reads it.

<!-- figure: block | One transformer block. Each sub-layer reads a normalized copy of the residual stream and adds its result back, so the stream itself only ever gets additions. -->

Of the pieces, **RMSNorm** is the plainest. It divides each row by its root
mean square (the square root of the mean of its d squared entries), so every
token's vector arrives at each sub-layer at about the same size. Without it,
sizes drift from layer to layer and training becomes unstable.

**Attention** is how tokens use each other. Row t of the stream starts out as
the embedding of token t alone, yet the next token depends on the ones before
it: after `the tap` an `e` is likely, and an open `(` will need a `)`. So each token gathers information
from the earlier ones, and it chooses which by their *content*, not by where
they are. (The mechanism is a lookup in a dictionary where every key matches a
little; "Attention is a soft dictionary" below takes the comparison further.)
For this, each token's vector is projected three ways, that is, multiplied by
three learned matrices:

- a **query** q ("what am I looking for"),
- a **key** k ("what do I contain"),
- a **value** v ("what I'll pass on").

Token t compares its query with the key of every token j by a dot product,
q_t · k_j: the larger it is, the better token j fits what token t is looking
for. Softmax (chapter 17) turns these scores into **attention weights** that
add up to 1, and token t's output is the weighted average of the values:

    weight(t, j) = softmax over j of  q_t · k_j / √d_h
    output_t     = Σ_j weight(t, j) · v_j

Here d_h is the length of each query, key and value. The √d_h keeps the dot
products near unit size (a section below shows why that matters). A **causal
mask** sets the weights for j > t to zero, so a token can only look at itself
and the past; a model trained to predict the future must not see it.

<!-- figure: attention | Real attention weights of the trained tiny model (last layer, first head) on the text "the tape is data". Row t shows how the character at position t spreads its attention over positions 0 to t: the denser the shading, the more weight. The empty triangle above the diagonal is the causal mask. -->

One attention gives each token one set of weights, one opinion about where to
look. **Multi-head** attention runs several smaller attentions side by side,
each with its own matrices and free to look for different things, and adds
their projected outputs. A head's width d_h is d divided by the number of
heads: the tiny model of chapter 20 splits d = 64 into 4 heads of 64 / 4 = 16
columns.

If you are the kind of reader who checks shapes (I am), here is one block's
attention with every shape, as `build` in `transformer.py` records it, for T
tokens:

    h        = rmsnorm(x)               [T, d]     x is the residual stream
    q, k, v  = h·Wq, h·Wk, h·Wv         [T, d_h]   per head; Wq, Wk, Wv are [d, d_h]
    scores   = q·kᵀ / √d_h              [T, T]     row t: token t's score for each j
    weights  = causal softmax(scores)   [T, T]     row t adds up to 1 over j ≤ t
    head     = (weights·v)·Wo           [T, d]     weights·v is [T, d_h]; Wo is [d_h, d]
    x        = x + sum of the heads     [T, d]

RoPE, later in this chapter, also rotates q and k by position, which doesn't
change their shapes.

## Build it: attention by hand

Fifteen lines of numpy are enough for one head. Save as
`python/mine/attend.py`:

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

The one head here is as wide as the input (d_h = d = 8), so q, k and v are
[5, 8], and the weights `p` are [5, 5]:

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

Each row is a set of weights that sum to 1, and row 0 puts all its weight on
column 0: the first token has nothing before it, so it can only look at
itself. The mask puts −∞ into the scores *before* the softmax, so the future
gets exactly 0 and the rest still sums to 1; zeroing the weights afterwards
would not do that.

The program then replaces token 3 with a new vector, and the outputs for
tokens 0 to 2 don't change at all (the line reads
`False False False True True`). That is what "causal" buys. One pass over a
sequence trains T predictions at once, none of which can cheat, and the same
property is what makes the cache of chapter 22 possible. The four `query at`
lines belong to the next idea.

**Positions.** There is a hole in everything so far: dot products don't know
where tokens are (exercise 3 lets you check). **RoPE** (rotary position
embedding) fills it by rotating each query and key by an angle proportional to
its position. Rotate q by the angle aθ and k by bθ, and their dot product
depends only on the difference (a − b)·θ, because turning both by the same
amount changes nothing. RoPE's gradient is the opposite rotation (`rope.comp`).

One angle isn't enough. A fast one tells neighbours apart but comes round again
after a few tokens; a slow one doesn't repeat but hardly sees one step. So the
columns are taken in pairs, and pair i gets its own speed:

    θ_i = 10,000^(−2i / d_h)       for i = 0, 1, …, d_h/2 − 1

The first pair turns by one radian per token and the last ones hardly move, like
the hands of a clock: seconds for the detail, hours for the overview.

In the output above, a query and key two apart give 0.8630 whether they are at
the start or at position 102. Move them one further apart, to positions 7 and
4, and the dot product drops to 0.5287.

**The feed-forward layer** is the other half of a block. Attention has moved
information between tokens; this layer transforms each token on its own.
Modern models use **SwiGLU**: (silu(x·W1) ⊙ (x·W3))·W2, where
silu(x) = x·σ(x) is a smooth gate and ⊙ multiplies entry by entry (chapter 3).
W1 and W3 are [d, f] and W2 is [f, d], for a hidden size f (128 in the tiny
model), so each token's d numbers are widened to f and then brought back to d.
The silu half decides, entry by entry, how much of the other half passes.

To see what RMSNorm does and what each sub-layer lets one token change in another, save it as `python/mine/sublayers.py`:

```python
import numpy as np
from attend import attention

def rmsnorm(x):
    return x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + 1e-5)

def swiglu(h, W1, W3, W2):
    a = h @ W1
    return (a / (1 + np.exp(-a)) * (h @ W3)) @ W2    # silu(a) = a * sigmoid(a)

rng = np.random.default_rng(0)
T, d, f = 5, 8, 16
x = rng.standard_normal((T, d)) * [[1], [10], [0.1], [3], [1]]    # tokens of very different sizes
rms = lambda m: np.sqrt((m ** 2).mean(axis=1))
print("row sizes before rmsnorm:", rms(x).round(2), " after:", rms(rmsnorm(x)).round(3))

Wq, Wk, Wv = (rng.standard_normal((d, d)) for _ in range(3))
W1, W3, W2 = (rng.standard_normal(s) for s in ((d, f), (d, f), (f, d)))
layers = {"attention": lambda x: attention(rmsnorm(x), Wq, Wk, Wv)[0],
          "feed-forward": lambda x: swiglu(rmsnorm(x), W1, W3, W2)}
other = x.copy()
other[1] = rng.standard_normal(d)                # another token at position 1
for name, layer in layers.items():
    moved = np.flatnonzero(abs(layer(other) - layer(x)).max(axis=1) > 1e-9)
    print(f"{name:12} outputs that change with token 1: {moved}")
```

```
$ uv run mine/sublayers.py
row sizes before rmsnorm: [ 0.66 11.2   0.07  2.    0.69]  after: [1.    1.    0.999 1.    1.   ]
attention    outputs that change with token 1: [1 2 3 4]
feed-forward outputs that change with token 1: [1]
```

RMSNorm brings rows whose sizes run from 0.07 to 11.2 to size 1 (the smallest ends at 0.999, because of the ε inside the root). The last two lines are the difference between the sub-layers. Replace token 1, and attention changes the outputs of tokens 1 to 4, which can all look back at it, and leaves token 0, which can't. The feed-forward layer changes the output of token 1 and of no other.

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

The softness is there for the gradient, since "the best match" has no slope.
Nudge a key and the best match stays the same, so the gradient is 0 almost
everywhere, until it suddenly jumps. With a softmax every key has some
influence on the result, and gradient descent can find out which should have
more. Chapter 1 made the same trade, for the same reason, when it put a
sigmoid in place of a step.

To ask four keys for the value of the third at four sharpnesses, save it as `python/mine/dictionary.py`:

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
d = 16
keys = rng.standard_normal((4, d))
values = np.array([0.0, 10.0, 20.0, 30.0])       # what each key holds
query = keys[2]                                  # ask for the third entry

def weights(sharpness, keys=keys):
    return softmax(sharpness * keys @ query / np.sqrt(d))

def lookup(sharpness, keys=keys):
    return weights(sharpness, keys) @ values

def slope(sharpness):
    """How much the answer changes per unit that key 0 moves toward the query."""
    nudged = keys.copy()
    nudged[0] += 0.001 * query
    return (lookup(sharpness, nudged) - lookup(sharpness)) / 0.001

if __name__ == "__main__":
    print("sharpness   weights on the four keys   value returned   size of the change per nudge of key 0")
    for sharpness in (0.1, 0.5, 1, 4):
        print(f"{sharpness:9} {weights(sharpness).round(2)}{lookup(sharpness):15.1f}{abs(slope(sharpness)):22.5f}")
```

```
$ uv run mine/dictionary.py
sharpness   weights on the four keys   value returned   size of the change per nudge of key 0
      0.1 [0.22 0.21 0.35 0.23]           15.9               1.39253
      0.5 [0.07 0.06 0.77 0.1 ]           19.0               2.75434
        1 [0.01 0.01 0.97 0.02]           19.9               0.67533
        4 [0. 0. 1. 0.]           20.0               0.00000
```

The sharpness multiplies the scores, as a longer vector would (see the next section). At 0.1 the answer is a blend of all four values, 15.9. At 4 it is the third value alone, 20.0, and the ordinary dictionary is back. The last column is why the softness matters: nudge key 0 toward the query and the answer moves at sharpness 0.5, where the weights are still spread out, but not at all at 4, where nothing short of a different best match changes the answer and there is no slope for gradient descent to follow.

<!-- figure: c19-dictionary | The weight on the matching key, and the size of the answer's change when another key is nudged, as the sharpness grows. The slope is largest while the lookup is still soft and gone once it is hard. -->

The comparison also explains why q, k and v are three different projections:
what a token is looking for, what it can be found by and what it hands over
are different things. A closing bracket looks for an opening one, and would be
ill served by finding another closing one.

## Scaling by √d_h

The **variance** of a random number is the average of its squared distance from
its average, and its square root is the number's typical size. Take a query and
a key of length d whose entries are independent with average 0 and variance 1.
Each product q_i·k_i then has average 0 and variance 1 · 1 = 1, and the
variances of d independent terms add. So q·k has variance d, and a typical size
of √d. The longer the vectors, the larger the scores, though nothing about the
*match* has changed, and softmax cares about size. This program measures how
much. Save as `python/mine/scale.py`:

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

These are random keys, so no key deserves attention. Yet with d = 1,024, one
of the 16 walks off with 96% of the weight on average. A softmax that lopsided
is flat at both ends: its gradient, s ⊙ (g − Σ g·s) for the output s and the
incoming gradient g (chapter 20), is close to 0, and the layer can't learn its
way out. Dividing by √d brings the spread back to 1 for every width, and the
model starts undecided. In the transformer, the d of this section is the head
width d_h.

## Adding instead of replacing

The addition in `x = x + f(x)` is what makes deep networks trainable at all.
A stack of random layers shows it: build one with and without the addition,
and measure how much gradient arrives at the bottom. Save as
`python/mine/depth.py`:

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

The residual column hardly moves, from 14 at one layer to 13 at 32. In the
plain stack the chain rule multiplies one matrix per layer, and here each
layer about halves the gradient, so 32 layers leave less than a billionth of
it and the first layers don't learn. Start with larger weights and it explodes
instead; for a product of that many factors there is no safe middle.

With the addition, each layer's derivative is the identity matrix I, which
changes nothing it multiplies, plus something:

    ∂(x + f(x)) / ∂x  =  I + ∂f/∂x

Multiply many of these out, and one of the terms is I · I · I …, a path from
the loss to every layer that nothing on the way can weaken. (The program also
starts deeper stacks with smaller weights, so that the sum of all the additions
doesn't grow with depth; GPT-2 did the same.) The network starts out as nearly
the identity, and each block learns a correction to it.

I find it helps to look at the stream from a block's side as well. Every block
reads the embedding plus everything the blocks before it added, and adds its
own output on top, so block 7 can use what block 2 added without blocks 3 to 6
having to pass it on.

## A stack of blocks

Each sub-layer has a limit that the other makes up for. Attention moves
information *between* tokens, but all it makes is averages, so it can't
compute much; the feed-forward layer computes, but on each token alone.
Alternate them and each block can work on what the previous one gathered. The
bigram model of chapter 17 is this architecture with 0 blocks: nothing moves
between tokens, so all it can use is the current one, and the next chapter
measures exactly what that costs.

The design also suits the hardware, in the terms of chapter 9. Every row of
every matrix here can be computed at the same time, for all tokens, so the
span depends on the number of blocks but hardly on the length of the text.
Older networks that read one token after another had a span as long as the
text, and a GPU running one had to finish token t before it could start on
token t + 1.

## Fill in the code

One causal head, as `mine/attend.py` builds it: the scaled scores, the mask
that hides the future, and the mix of values. The checks look at what each
token may see: changing token 3 must leave tokens 0 to 2 as they were.

```python exercise=attention file=mine/ex_attention.py
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(x, Wq, Wk, Wv):
    """One causal head: each token mixes the values of itself and the tokens before it."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv              # [T, d_h] each
    scores = ___                                  # [T, T], divided by the square root of d_h
    future = np.triu(np.ones_like(scores), 1) == 1
    p = softmax(___)                              # the future gets probability 0
    return ___, p

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, Ws = rng.standard_normal((5, 8)), [rng.standard_normal((8, 4)) for _ in range(3)]
    out, p = attention(x, *Ws)
    print(p.round(2))
```

```python check=attention
import numpy as np
from ex_attention import attention

rng = np.random.default_rng(0)
x, Ws = rng.standard_normal((5, 8)), [rng.standard_normal((8, 4)) for _ in range(3)]
out, p = attention(x, *Ws)

def test_the_shapes():
    assert out.shape == (5, 4) and p.shape == (5, 5)

def test_each_row_adds_up_to_1_and_ignores_the_future():
    assert np.allclose(p.sum(axis=1), 1) and np.all(np.triu(p, 1) == 0)

def test_the_first_token_sees_only_itself():
    assert np.allclose(out[0], x[0] @ Ws[2])

def test_a_later_token_changes_nothing_before_it():
    changed = x.copy()
    changed[3] = rng.standard_normal(8)
    assert np.allclose(attention(changed, *Ws)[0][:3], out[:3])

def test_the_scores_are_scaled():
    q, k = x @ Ws[0], x @ Ws[1]
    s = q @ k.T / 2.0                             # d_h = 4
    s = np.where(np.triu(np.ones((5, 5)), 1) == 1, -np.inf, s)
    e = np.exp(s - s.max(axis=1, keepdims=True))
    assert np.allclose(p, e / e.sum(axis=1, keepdims=True))
```

```python solution=attention
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(x, Wq, Wk, Wv):
    """One causal head: each token mixes the values of itself and the tokens before it."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv              # [T, d_h] each
    scores = q @ k.T / np.sqrt(k.shape[1])        # [T, T], divided by the square root of d_h
    future = np.triu(np.ones_like(scores), 1) == 1
    p = softmax(np.where(future, -np.inf, scores))   # the future gets probability 0
    return p @ v, p

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, Ws = rng.standard_normal((5, 8)), [rng.standard_normal((8, 4)) for _ in range(3)]
    out, p = attention(x, *Ws)
    print(p.round(2))
```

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
