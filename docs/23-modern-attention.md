# 23. Modern attention

**Read:** the config files linked at the end. Most sizes in this chapter
are a line in one of them.
**Write:** five small programs in `python/mine/`, all in numpy.

Chapter 19's attention is from 2017 and still correct, but the texts it reads
have grown: a coding agent reads a million tokens, and each new token compares
itself with all of them, in every layer. Two costs grow with the text:
*memory*, because every token leaves keys and values in the cache (chapter 22),
and *reading*, because every new token reads the whole cache.

Almost every change to attention since 2017 lowers one of the two. This chapter
builds the main ones, up to those in DeepSeek-V4 and LongCat-2.0.

## The size of the cache

In chapter 19's multi-head attention (MHA), a layer with H heads of width d_h
leaves H keys and H values per token:

    numbers per token and layer = 2 · H · d_h

The first saving comes from sharing. In **multi-query attention** (MQA) all
heads use one key and one value, while each keeps its own query. That is as far
as sharing can go, and it costs some quality. **Grouped-query attention** (GQA)
is the compromise most open models use: the query heads form G groups (32 heads
in 8 groups, for example), and each group shares one key and value.

    MHA   2 · H · d_h          every head its own
    GQA   2 · G · d_h          one per group of heads
    MQA   2 · d_h              one for all
    MLA   d_c + d_r            one compressed vector for all (next section)

Save as `python/mine/cachesize.py`:

```python
# Numbers one token leaves in the cache of one layer, from each model's config.json.
models = [                                       # name, layers, numbers per layer
    ("Llama 3.1 8B, 8 key-value heads", 32, 2 * 8 * 128),
    ("Qwen3 8B, 8 key-value heads", 36, 2 * 8 * 128),
    ("DeepSeek-V3 if it had full heads", 61, 2 * 128 * 128),
    ("DeepSeek-V3, latent 512 + 64", 61, 512 + 64),
]
print(f"{'':34}{'per layer':>10}{'per token':>12}{'128K tokens':>13}")
for name, layers, n in models:
    size = 2 * layers * n                        # bf16: 2 bytes per number
    print(f"{name:34}{n:10,}{size / 1024:9.0f} KB{size * 131072 / 1e9:10.1f} GB")
```

```
$ uv run mine/cachesize.py
                                   per layer   per token  128K tokens
Llama 3.1 8B, 8 key-value heads        2,048      128 KB      17.2 GB
Qwen3 8B, 8 key-value heads            2,048      144 KB      19.3 GB
DeepSeek-V3 if it had full heads      32,768     3904 KB     524.0 GB
DeepSeek-V3, latent 512 + 64             576       69 KB       9.2 GB
```

The last column is the cache of one conversation. DeepSeek-V3 has 671 billion
parameters and Llama 3.1 8B has 8 billion, yet V3's cache is about half the
size. With ordinary heads it would be 57 times larger, and one conversation
would fill several GPUs.

## Build it: latent attention

**Multi-head latent attention** (MLA) comes from DeepSeek-V2; DeepSeek-V3, Kimi
K2 and LongCat use it too. Squeeze each token's vector h into a small **latent**
c of d_c numbers, and cache only that. Every head's key and value are linear
functions of c:

    c = h W↓             the latent: 512 numbers in V3, cached
    k = c W↑k            one matrix per head
    v = c W↑v

Taken literally, this saves memory and wastes time: each new token would rebuild
all the past keys and values. One line of algebra avoids that. The score of a
query against a past key is

    q · k  =  q · (c W↑k)  =  (q W↑kᵀ) · c

So move the matrix to the other side: change the query once, and compare it with
the latents directly. The values work the same way (average the latents first,
then expand the one average).

<!-- figure: latent | Latent attention. Only the two vectors with heavy outlines are cached. The keys and values of the 128 heads exist on paper; the algebra above means they never have to be computed for past tokens. -->

Position spoils this. RoPE turns each key by an angle that depends on its
position, so a different rotation would come between c and W↑k for every token,
and the matrix could no longer be moved. DeepSeek's answer is to **decouple**
it: a separate, small key carries the position. It is d_r = 64 numbers wide in
V3, shared by all heads, rotated, then cached. The two scores are added:

    score = (q · k + q_rot · k_rot) / √(d_h + d_r)

Save as `python/mine/latent.py`. It computes every head's output twice, once by
rebuilding the keys and values and once from the latents:

```python
import numpy as np
from attend import rotate, softmax

rng = np.random.default_rng(0)
T, d = 12, 64                                    # tokens, model width
H, dh = 8, 8                                     # heads, width of a head
# the latent, and the small rotary part
dc, dr = 12, 2

Wq, Wdown = rng.standard_normal((H, d, dh)), rng.standard_normal((d, dc))
Wk_up = rng.standard_normal((H, dc, dh))
Wv_up = rng.standard_normal((H, dc, dh))
Wq_rot, Wk_rot = rng.standard_normal((H, d, dr)), rng.standard_normal((d, dr))

x = rng.standard_normal((T, d)) / 8
# (T, dc): cached, shared by all heads
c = x @ Wdown
# (T, dr): cached too
k_rot = np.stack([rotate(x[t] @ Wk_rot, t) for t in range(T)])

def heads(t, absorbed):
    """Every head's output for token t, from the cache alone."""
    out = []
    for h in range(H):
        q_rot = rotate(x[t] @ Wq_rot[h], t)
        # move Wk_up to the query: keys stay latent
        if absorbed:
            q = x[t] @ (Wq[h] @ Wk_up[h].T)
            scores = c[:t + 1] @ q
        # rebuild every past key, then compare
        else:
            scores = (c[:t + 1] @ Wk_up[h]) @ (x[t] @ Wq[h])
        p = softmax((scores + k_rot[:t + 1] @ q_rot) / np.sqrt(dh + dr))
        if absorbed:
            # average latents, then expand once
            out.append((p @ c[:t + 1]) @ Wv_up[h])
        else:
            # expand every value, then average
            out.append(p @ (c[:t + 1] @ Wv_up[h]))
    return np.array(out)

gap = max(abs(heads(t, True) - heads(t, False)).max() for t in range(T))
print(f"cached per token: {2 * H * dh} numbers with full heads, {dc + dr} with the latent")
print(f"largest difference between the two ways: {gap:.1e}")
```

```
$ uv run mine/latent.py
cached per token: 128 numbers with full heads, 14 with the latent
largest difference between the two ways: 1.0e-14
```

The two ways agree to rounding, and the cache is nine times smaller (14 numbers
per token against 128). As with chapter 15's fusion, the saving comes from never
building an intermediate result: the second way makes no head's keys or values
for past tokens. The latent has a price, though. Eight
heads of width 8 could hold 64 independent numbers per key; here they all come
from the same 12. The bet is that heads repeat each other anyway, and DeepSeek
reports that MLA did better than full heads in its comparison.

## Reading less: windows and first tokens

The second cost is reading, and the simplest way to read less is a **sliding
window**: each token sees only the last w tokens. Stacked layers still pass
information along, w tokens further in each layer.

To see how far one token reaches through stacked layers with a window of 3, save it as `python/mine/window.py`:

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
T, d, w, layers = 16, 8, 3, 4                    # each token sees itself and the 2 before it
Ws = [[rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(3)] for _ in range(layers)]
near = np.tril(np.ones((T, T))) - np.tril(np.ones((T, T)), -w)   # 1 where the key is within the window

def layer(x, Wq, Wk, Wv):
    scores = (x @ Wq) @ (x @ Wk).T / np.sqrt(d)
    return x + softmax(np.where(near == 1, scores, -np.inf)) @ (x @ Wv)

def noticed():
    """After each layer, the positions whose vector changed when token 0 did."""
    x = rng.standard_normal((T, d))
    changed = x.copy()
    changed[0] = rng.standard_normal(d)          # another first token
    found = []
    for W in Ws:
        x, changed = layer(x, *W), layer(changed, *W)
        found.append(np.flatnonzero(abs(changed - x).max(axis=1) > 1e-12))
    return found

if __name__ == "__main__":
    print(f"window {w}, token 0 changed; positions that notice, after each layer:")
    for n, positions in enumerate(noticed(), 1):
        print(f"  {n} layers: positions {positions.min()} to {positions.max()}")
```

```
$ uv run mine/window.py
window 3, token 0 changed; positions that notice, after each layer:
  1 layers: positions 0 to 2
  2 layers: positions 0 to 4
  3 layers: positions 0 to 6
  4 layers: positions 0 to 8
```

The first token is replaced, and the program lists the positions whose vectors change. A window of 3 reaches 2 positions further with each layer: positions 0 to 2 after one layer, 0 to 8 after four. Nothing outside that range can have heard of the change.

<!-- figure: c23-window | Which positions notice a change to token 0, after each layer, with a window of 3. Each layer reaches two positions further. -->

With the window alone, a trained model falls apart as soon as the first tokens
slide out. The softmax is to blame: its weights must sum to 1, so a head with
nothing to say still has to park its weight somewhere, and models learn to park
it on the first tokens, which every query can see. These are **attention
sinks**. Keep them beside the window, and the window works.

DeepSeek-V4 and Qwen give a head a proper way to say nothing instead. V4 gives
every head a learned number z that joins the softmax but has no value attached:

    p_t = e^(s_t) / (e^z + Σ_j e^(s_j))

When every score is far below z, the weights sum to nearly 0. Qwen's **gated
attention** multiplies the head's output by a sigmoid, a gate between 0 and 1
that can close.

<!-- figure: attention-patterns | What each token reads, in four designs. Full attention grows with the square of the text. The other three keep the newest tokens and add a way to reach the rest: the first tokens, a chosen few, or everything in a coarser form. -->

To see the total weight of a head with a sink, for scores that match nothing, one token or several, save it as `python/mine/sink.py`:

```python
import numpy as np

def weights(scores, z=0.0):
    """Attention weights with a sink: the softmax has one more entry, z, that holds no value."""
    e = np.exp(np.append(scores, z))
    return (e / e.sum())[:-1]

cases = {"nothing matches": np.array([-6.0, -7.0, -6.5, -8.0]),
         "one clear match": np.array([-6.0, 3.0, -6.5, -8.0]),
         "many matches": np.array([2.0, 2.5, 3.0, 2.2])}
print("case               sum of weights, plain softmax   with a sink at z = 0")
for name, scores in cases.items():
    plain = np.exp(scores) / np.exp(scores).sum()
    print(f"{name:18}{plain.sum():20.2f}{weights(scores).sum():28.3f}")
```

```
$ uv run mine/sink.py
case               sum of weights, plain softmax   with a sink at z = 0
nothing matches                   1.00                       0.005
one clear match                   1.00                       0.953
many matches                      1.00                       0.980
```

A plain softmax makes the weights add up to 1 whatever the scores, even when nothing matches. With the sink at z = 0, a head whose scores are all far below it passes on a total weight of 0.005, and a head with a clear match or several passes on 0.95 or more, as before: the sink only matters when there is nothing to say.

## Build it: choosing what to read

A window forgets the middle, yet for any one query most of the middle doesn't
matter: a few tokens carry nearly all the weight. If something cheap could pick
out those few, attention could read only them.

That is **DeepSeek Sparse Attention** (DSA), in V3.2. A small **indexer** gives
every past token t a score:

    I_t = Σ_j w_j · ReLU(q_j · k_t)

The query q_j and the weight w_j come from the current token, one of each per
indexer head j. The key k_t is only 128 numbers, shared by all the heads. The
2,048 best tokens go to ordinary attention, and the others are skipped.

How does the indexer learn? Choosing the top k has no useful gradient: move a
score a little, and either nothing changes or a token jumps in. So it gets a
teacher, the attention itself. Run the full attention, and make the softmax of
the indexer's scores match the attention's weights p. The loss is chapter 17's
KL divergence, and its gradient has the form chapter 17 found for cross-entropy,
softmax minus one-hot, with p where the one-hot was:

    ∂L/∂I = softmax(I) − p

Save as `python/mine/indexer.py`. I wrote the backward pass by hand; the formula
above has already dealt with the softmax, so only two matrix products and a ReLU
are left. (w is a plain parameter here, not computed from the query.)

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
# context, width, indexer width, tokens kept
T, d, r, k = 256, 32, 8, 16
Wq, Wk = (rng.standard_normal((d, 16)) @ rng.standard_normal((16, d)) / 32
          for _ in range(2))

def batch(n=32):
    """n queries, each over its own context of T tokens, with the full attention's weights."""
    x, ctx = rng.standard_normal((n, d)), rng.standard_normal((n, T, d))
    return x, ctx, softmax(np.einsum("nd,ntd->nt", x @ Wq, ctx @ Wk))

def score(x, ctx):
    """The indexer: w * ReLU(q . k), summed over its heads."""
    q, key = np.einsum("nd,hdr->nhr", x, A), ctx @ B
    dot = np.einsum("nhr,ntr->nht", q, key)
    return q, key, dot, np.einsum("h,nht->nt", w, np.maximum(dot, 0))

def covered(s, p):
    """How much of the full attention's weight sits on the k best-scored tokens."""
    best = np.argpartition(-s, k, axis=1)[:, :k]
    return np.take_along_axis(p, best, axis=1).sum(axis=1).mean()

heads = 4
A, B = rng.standard_normal((heads, d, r)) / 8, rng.standard_normal((d, r)) / 8
w = np.ones(heads)
test = batch(500)
print(f"keeping {k} of {T} tokens covers this share of the attention:")
print(f"  the last {k}               {covered(np.tile(np.arange(T), (500, 1)), test[2]):.2f}")
print(f"  the true best {k}          {covered(test[2], test[2]):.2f}")
m = [np.zeros_like(v) for v in (A, B, w)]
s2 = [np.zeros_like(v) for v in (A, B, w)]
for step in range(1001):
    if step in (0, 30, 100, 1000):
        print(f"  the indexer, step {step:4}   {covered(score(*test[:2])[3], test[2]):.2f}")
    x, ctx, p = batch()
    q, key, dot, s = score(x, ctx)
    # gradient of KL(p || softmax(s)) with respect to s
    g = (softmax(s) - p) / len(x)
    gd = g[:, None] * w[None, :, None] * (dot > 0)       # back through w * ReLU
    grads = (np.einsum("nd,nht,ntr->hdr", x, gd, key, optimize=True),
             np.einsum("ntd,nht,nhr->dr", ctx, gd, q, optimize=True),
             np.einsum("nt,nht->h", g, np.maximum(dot, 0)))
    for i, (v, gr) in enumerate(zip((A, B, w), grads)):  # Adam, chapter 6
        m[i] += 0.1 * (gr - m[i])
        s2[i] += 0.001 * (gr * gr - s2[i])
        mean, square = m[i] / (1 - 0.9 ** (step + 1)), s2[i] / (1 - 0.999 ** (step + 1))
        v -= 0.01 * mean / (np.sqrt(square) + 1e-8)
```

```
$ uv run mine/indexer.py
keeping 16 of 256 tokens covers this share of the attention:
  the last 16               0.07
  the true best 16          0.75
  the indexer, step    0   0.07
  the indexer, step   30   0.56
  the indexer, step  100   0.73
  the indexer, step 1000   0.74
```

Sixteen tokens of 256 carry three quarters of the attention, if they are the
right sixteen. The most recent sixteen get 0.07, no more than any others would
(this toy has no sense of order; real text does). The indexer starts from that
same 0.07, and after 100 steps it finds nearly all of the weight that sixteen
tokens can hold, with keys of 8 numbers instead of 32.

DeepSeek trains its indexer in two stages, and `indexer.py` is the first one in
miniature: the indexer learns alone, while the model is frozen and still reads
everything. Then the selection is switched on, and the model learns to work
with it.

### The indexer becomes the bottleneck

The attention now reads a fixed 2,048 tokens, but the indexer still scores
every token. LongCat's engineers timed both, per layer, while generating:

| context | indexer | attention on the chosen | indexer's share |
|---:|---:|---:|---:|
| 4K | 0.034 ms | about 0.10 ms | 26% |
| 128K | 0.154 ms | about 0.10 ms | 61% |
| 1M | 0.930 ms | about 0.10 ms | 90% |

There is a second problem, one you met in chapter 8: 2,048 scattered reads of
1,152 bytes each, which in their measurements reached about 4.5% of the memory's
bandwidth. **LongCat Sparse Attention** (LSA) goes after both problems:

1. Of the 2,048 tokens, the first 16 and the last 1,024 are always taken (sinks
   and a window). They hold about 83% of the attention, and they are
   contiguous, so they can be read in a row. The indexer picks only the
   remaining 1,008.
2. One choice serves two layers. Neighbouring layers look at much the same
   tokens: reusing one layer's choice in the next still covers 93% of the
   attention, and the indexer is trained for both. With four layers per choice,
   accuracy fell.
3. The choice is made in two steps. Score pages of 128 tokens by the averages
   of their keys, keep the best 1,024 pages, then score only the tokens in
   those. This needs no training. For L tokens the indexer's work goes from L
   scores to L/128 + 1,024 · 128, so it pays only for long texts: LongCat uses
   it to read prompts of 256K tokens and more.

## Build it: compressing the past

DeepSeek-V4 shortens the list itself, by **compression**. Every 4 tokens become
one entry:

    entry_i = Σ_t S_t ⊙ C_t,     t over block i and the block before it

C_t is a projection of token t. S_t says how much of it to mix in: it is a
softmax over the 8 tokens, taken *separately for each column*, so column 1 can
come from one token and column 2 from another. The entry is the key and the
value at once, for all heads. DSA's indexer then picks 1,024 of these entries.

An entry exists only when its block is finished, so a token in the middle of a
block that read its entry would be reading words not yet written. V4 reads
finished blocks only, and keeps the last 128 tokens uncompressed, as a window,
to fill the gap.

<!-- figure: compress | Compression, with a window. The newest entry may end a few tokens back; the window covers what it misses. -->

Save as `python/mine/compress.py`. The test is the one from chapter 19: change
one token and see whose output changes.

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
# block length, width, recent tokens kept whole
m, d, window = 4, 8, 4
Wq, Wkv = rng.standard_normal((d, d)), rng.standard_normal((d, d))
Wa, Za, Wb, Zb = (rng.standard_normal((d, d)) for _ in range(4))
Ba, Bb = rng.standard_normal((m, d)), rng.standard_normal((m, d))

def squeeze(x):
    """One entry per finished block of m tokens, mixed from that block and the one before."""
    entries = []
    for i in range(len(x) // m):
        now, before = x[i * m:(i + 1) * m], x[(i - 1) * m:i * m] if i else x[:0]
        logits = np.vstack([before @ Zb + Bb[:len(before)], now @ Za + Ba])
        values = np.vstack([before @ Wb, now @ Wa])
        share = np.exp(logits - logits.max(axis=0))
        # one softmax per column, over up to 2m tokens
        share /= share.sum(axis=0)
        entries.append((share * values).sum(axis=0))
    return np.array(entries).reshape(-1, d)

def attend(x, only_finished=True):
    entries, recent, out = squeeze(x), x @ Wkv, []
    for t in range(len(x)):
        done = (t + 1) // m if only_finished else -(-(t + 1) // m)
        kv = np.vstack([entries[:done], recent[max(0, t + 1 - window):t + 1]])
        # one matrix: key and value
        out.append(softmax(kv @ (x[t] @ Wq) / np.sqrt(d)) @ kv)
    return np.array(out)

if __name__ == "__main__":
    x = rng.standard_normal((16, d))
    y = x.copy()
    y[10] += 1                                   # change token 10: who notices?
    for finished in (True, False):
        change = abs(attend(y, finished) - attend(x, finished)).max(axis=1)
        moved = np.flatnonzero(change > 1e-12)
        print(f"only finished blocks: {finished!s:5}  outputs that change: {moved}")
    print("entries for 16 tokens:", squeeze(x).shape)
```

```
$ uv run mine/compress.py
only finished blocks: True   outputs that change: [10 11 12 13 14 15]
only finished blocks: False  outputs that change: [ 8  9 10 11 12 13 14 15]
entries for 16 tokens: (4, 8)
```

Token 10 is in block 2 (tokens 8 to 11). With finished blocks only, outputs 10
to 15 change and nothing before them does; with the unfinished block too, tokens
8 and 9 know about token 10 before it is written. In training such a model
would score wonderfully (it gets to peek at the answer), and in use it would
fail. My advice: when a language model's loss looks too good, run this test.

V4 alternates this layer with a coarser one, whose blocks of 128 tokens are few
enough to read without an indexer. The figure counts what one query reads in
one layer:

<!-- figure: read-cost | Numbers read from the cache by one query, in one layer, computed from the models' config files. DeepSeek-V3 reads every token. The indexed designs read all the small index keys, then a fixed number of full entries. At 1K to 2K tokens V3.2's index costs more than it saves. -->

At a million tokens, reading everything means 604 million numbers per query and
layer. V3.2 reads 135 million, nearly all of them index keys; V4 reads 34
million in one kind of layer and 4 million in the other. Every line still rises
with the length, though: these designs flatten the slope, and none gets it to
zero.

The newest, DeepSeek-V4.1-Flash, goes further in the same directions: layers
share caches and choices in groups, and an early layer picks 16,384 candidates
that the later ones search.

## Build it: a memory of fixed size

To get the slope to zero, drop the softmax. Attention then becomes a sum that
can be kept up to date:

    out = Σ_t v_t (k_t · q)  =  S q,     S = Σ_t v_t k_tᵀ

S is one d × d matrix, however long the text is. This is **linear attention**.
Writing is S ← S + v kᵀ, and reading is one matrix-vector product.

The trouble is that adding never forgets anything: store a second value under
the same name (the same key), and reading gives the sum of both. The **delta
rule** first looks up what the memory says now, and writes only the difference:

    S ← S + β (v − S k) kᵀ

That is a step of gradient descent on ½‖S k − v‖² with learning rate β: chapter
2's algorithm, running inside the forward pass of a model that is itself trained
by it. Save as `python/mine/delta.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
d, names = 32, 8

def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

# eight names, each with a current value
keys = unit(rng.standard_normal((names, d)))
print("updates   add only   delta rule     (error when asked for each name's latest value)")
for writes in (8, 32, 128, 512):
    add, delta, latest = np.zeros((d, d)), np.zeros((d, d)), {}
    for t in range(writes):
        i, v = t % names, unit(rng.standard_normal(d))
        k = keys[i]
        # linear attention: pile everything up
        add += np.outer(v, k)
        # write only what the memory gets wrong
        delta += np.outer(v - delta @ k, k)
        latest[i] = v
    error = [np.mean([np.linalg.norm(S @ keys[i] - v) for i, v in latest.items()])
             for S in (add, delta)]
    print(f"{writes:7}{error[0]:11.2f}{error[1]:13.2f}")
```

```
$ uv run mine/delta.py
updates   add only   delta rule     (error when asked for each name's latest value)
      8       0.48         0.31
     32       1.74         0.35
    128       4.41         0.40
    512       8.10         0.40
```

Eight names get new values over and over. The sum gets worse with every write,
from 0.48 after 8 writes to 8.10 after 512, because every old value is still in
it; the delta rule's error levels off at 0.4. It stays above 0 because the
eight random keys overlap a little, so writing under one name smudges the
others. A full cache would make no such error, and the smudge is the price of a
fixed size.

**Gated DeltaNet**, the version in Qwen, adds a second number α between 0 and 1
that shrinks the whole memory to α S before the delta rule is applied, so that
the model can clear it when the subject changes:

    S ← α S (I − β k kᵀ) + β v kᵀ

A fixed memory gives up exact recall, so the models mix layers: cheap ones with
a fixed memory, and every so often a full attention layer that can look up the
exact word. Chapter 26's student, Qwen3.5-0.8B, has a fixed memory in 18 of its
24 layers, and every fourth layer is full attention.

## QK-norm and YaRN

Nothing stops q · k from growing during training, and when scores get large, the
softmax puts everything on one token and its gradient vanishes. **QK-norm**
normalizes q and k first (RMSNorm on each), which bounds every score. Qwen3 does
it, and V4 normalizes its queries and entries too.

To see how large the scores get as q and k grow, with and without normalizing them first, save it as `python/mine/qknorm.py`:

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
d = 64
rmsnorm = lambda x: x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + 1e-5)

print("size of q and k   largest score   largest weight   after QK-norm: score, weight")
for size in (1, 4, 16):
    q = size * rng.standard_normal((1000, d))
    k = size * rng.standard_normal((1000, 16, d))
    raw = np.einsum("nd,njd->nj", q, k) / np.sqrt(d)
    unit = np.einsum("nd,njd->nj", rmsnorm(q), rmsnorm(k)) / np.sqrt(d)
    print(f"{size:15}{raw.max():16.1f}{softmax(raw).max(axis=1).mean():15.2f}{unit.max():17.1f}{softmax(unit).max(axis=1).mean():10.2f}")
```

```
$ uv run mine/qknorm.py
size of q and k   largest score   largest weight   after QK-norm: score, weight
              1             4.7           0.25              3.8      0.25
              4            64.9           0.91              3.8      0.24
             16           992.3           0.99              3.7      0.24
```

The scores are divided by √d, as in chapter 19, and the keys are random, so no weight deserves to be large. Even so, with entries 4 times larger the biggest score is 64.9 and the largest weight 0.91, and at 16 times the softmax is nearly a one-hot (0.99), with next to no gradient. After RMSNorm on q and k the largest score stays near 3.8 whatever the size, and it cannot exceed √d = 8.

A model trained on 4,096 positions has never seen the angles of position
100,000. **YaRN** stretches RoPE: it slows the slow rotations down (on chapter
19's clock, the hour hand), so that long distances land on angles the model
knows, and leaves the fast ones, which tell neighbours apart, as they are. Kimi
K2's config has it with a factor of 32: 4,096 · 32 = 131,072.

One rule where the real YaRN blends is enough to see what stretching does; save it as `python/mine/yarn.py`:

```python
import numpy as np

dh, trained, factor = 64, 4096, 32
theta = 10000.0 ** (-2 * np.arange(dh // 2) / dh)        # radians per token, for each pair of columns
slow = theta * trained < 2 * np.pi                       # pairs that never made a full turn in training
stretched = np.where(slow, theta / factor, theta)        # a simple YaRN: slow only the slow pairs down

print("pair   turns in training   turns at 131,072: plain   stretched")
for i in (0, 8, 16, 24, 31):
    turns = lambda angle, n: angle[i] * n / (2 * np.pi)
    print(f"{i:4}{turns(theta, trained):18.3f}{turns(theta, 131072):25.3f}{turns(stretched, 131072):12.3f}")
```

```
$ uv run mine/yarn.py
pair   turns in training   turns at 131,072: plain   stretched
   0           651.899                20860.757   20860.757
   8            65.190                 2086.076    2086.076
  16             6.519                  208.608     208.608
  24             0.652                   20.861       0.652
  31             0.087                    2.782       0.087
```

Pairs 0 to 16 turn hundreds of times within the 4,096 positions of training, so the rule leaves them alone. Pair 31 turns 0.087 of a turn in training; plain RoPE would have it turn 2.78 turns at position 131,072, an angle the model has never met. With its speed divided by 32 it is back at 0.087, and so is pair 24 at 0.652. (The real YaRN blends the two rules over a range of pairs instead of switching at one.)

## The designs side by side

The table lines up the designs on the chapter's two costs, for one layer, with
what each one pays for its savings in the last column:

| design | memory: the cache holds | reading: one new token reads | gives up |
|---|---|---|---|
| MHA | 2 · H · d_h numbers per token | the whole cache | nothing (the reference) |
| GQA, MQA | 2 · G · d_h or 2 · d_h per token | the whole cache | some independence between heads |
| MLA | d_c + d_r per token | the whole cache | keys and values limited to a latent |
| window + sinks | w tokens and the first few | the whole cache | the middle |
| DSA, LSA | MLA's, plus an index key per token | the index, then 2,048 tokens | what the indexer misses |
| compression | 1 entry per 4 or 128 tokens, and a window | an index, then 1,024 entries; or every entry | detail within a block |
| linear, delta | one d × d matrix | the whole cache | exact recall |

Watch the middle columns as the text grows. GQA, MQA and MLA shrink memory and
reading by the same factor, but both still grow with every token. Selection
(DSA, LSA) leaves the cache as it is, or a little larger, and cuts the reading
to small index keys plus a fixed number of entries. Compression turns L tokens
into L/4 or L/128 entries. Only a window and a fixed-size memory stop both costs
from growing, and they are also the two that forget. No model in this chapter
uses either alone: LSA and V4 keep a window beside what they select or
compress, and Qwen3.5-0.8B puts full attention among its fixed-memory layers.

I'd read the papers' own comparisons with care. Each team tests its design in
its own model with its own data, and few of those tests are repeated by anyone
else. Until they are, I wouldn't rank these designs; I'd choose by the table's
last column, by asking which of those losses my own texts can afford.

## Warm-ups

On paper (P) and in the Python interpreter (I).
[Answers](answers.md#chapter-23).

- **P1.** A layer has 64 heads of width 128. How many numbers does a token leave in
  its cache with MHA, with GQA in 8 groups, with MQA, and with a latent of 512 plus
  a rotary key of 64?
- **P2.** In LSA's two-step choice, L tokens cost L/128 + 131,072 scores instead of
  L. From which length on is that fewer?
- **P3.** The memory S is zero and k is a unit vector. Write v₁ under k, then v₂, with
  linear attention and with the delta rule at β = 1. What does each return for k? And
  with β = ½?
- **I1.** Compute the softmax of the scores (−4, −4, −4). Then add DeepSeek-V4's sink with
  z = 0 to the denominator. How much weight is left for the tokens?

## Exercises

1. In `latent.py`, rotate c itself instead of the separate key, and try to move
   the matrix to the query. Where does the algebra stop?
2. In `indexer.py`, keep 8 and 64 tokens. How far is the indexer from the true
   best? Then make its keys 2 wide.
3. Add LSA's pages to `indexer.py`: average the keys in groups of 8, keep the 8
   best groups, and score only inside them. How much weight is lost? Why is
   random text the hardest case for this?
4. Give `compress.py` an indexer that keeps the best 2 finished entries.
5. Add the gate α to `delta.py`. Switch to eight new keys halfway. Does α = 0.9
   help or hurt before the switch, and after?
6. Compute the cache of a model you use, from its `config.json`.

## Further reading

- Shazeer, "Fast transformer decoding: one write-head is all you need", 2019. MQA. <https://arxiv.org/abs/1911.02150>
- Ainslie et al., "GQA: training generalized multi-query transformer models from multi-head checkpoints", EMNLP 2023. <https://arxiv.org/abs/2305.13245>
- DeepSeek-AI, "DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model", 2024. MLA. <https://arxiv.org/abs/2405.04434>
- DeepSeek-AI, "DeepSeek-V3 technical report", 2024. <https://arxiv.org/abs/2412.19437>
- DeepSeek-AI, "DeepSeek-V3.2: pushing the frontier of open large language models", 2025. Sparse attention with an indexer. <https://arxiv.org/abs/2512.02556>
- DeepSeek-AI, "DeepSeek-V4: towards highly efficient million-token context intelligence", 2026. Compressed attention; its model page has a readable PyTorch version. <https://arxiv.org/abs/2606.19348>, <https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py>
- DeepSeek-AI, "DeepSeek-V4.1-Flash: pushing the limits of KV cache compression", 2026. <https://arxiv.org/abs/2609.19969>
- Zan et al., "LongCat sparse attention: taming the lightning via streaming-aware hierarchical cross-layer indexing", 2026. The timings in this chapter. <https://arxiv.org/abs/2608.01662>
- Yuan et al., "Native sparse attention: hardware-aligned and natively trainable sparse attention", 2025. DeepSeek's earlier design. <https://arxiv.org/abs/2502.11089>
- Beltagy, Peters and Cohan, "Longformer: the long-document transformer", 2020. Sliding windows. <https://arxiv.org/abs/2004.05150>
- Xiao et al., "Efficient streaming language models with attention sinks", ICLR 2024. <https://arxiv.org/abs/2309.17453>
- Qiu et al., "Gated attention for large language models: non-linearity, sparsity, and attention-sink-free", 2025. <https://arxiv.org/abs/2505.06708>
- Yang, Kautz and Hatamizadeh, "Gated delta networks: improving Mamba2 with delta rule", ICLR 2025. <https://arxiv.org/abs/2412.06464>
- Kimi team, "Kimi linear: an expressive, efficient attention architecture", 2025. A hybrid of delta and full attention. <https://arxiv.org/abs/2510.26692>
- Henry et al., "Query-key normalization for transformers", 2020. <https://arxiv.org/abs/2010.04245>
- Peng et al., "YaRN: efficient context window extension of large language models", ICLR 2024. <https://arxiv.org/abs/2309.00071>
- The config files: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json), [V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json), [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json), [LongCat-2.0](https://huggingface.co/meituan-longcat/LongCat-2.0/blob/main/config.json), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json).
