# 24. Experts, streams and drafts

**Read:** DeepSeek-V4's `inference/model.py`, linked at the end. After this
chapter and the last one you can read all of it.
**Write:** three programs in `python/mine/`: a router that balances itself, a
residual connection with four streams, and a decoder that guesses ahead.

Attention is half of a transformer block, and chapter 23 was about that half.
This chapter covers what changed everywhere else: the feed-forward layer, the
wires between blocks, the way the finished model writes, and, at the end, a
lookup table that goes back to chapter 17. The four mechanisms have nothing to
do with each other, but each answers the same question as the changes to
attention in chapter 23: what can the model avoid reading, storing or computing
for this token? Experts and lookup tables give a model a great many parameters
and touch only a few of them per token; the extra streams widen the residual
connection while the blocks cost what they did; and drafts let one read of the
weights produce several tokens.

## Many small layers instead of one

Chapter 22 introduced the **mixture of experts**: many feed-forward layers, of
which a router picks a few per token. Written out:

    s = scores(h)                       one number per expert
    chosen = the K largest of s
    out = h + shared(h) + Σ g_i · expert_i(h),     i in chosen

The weights g come from the scores. (Real layers normalize h first, as in
chapter 19.) Most of a large model's parameters are in these experts, and at
any moment most of them sit unused: DeepSeek-V4-Pro has 1.6 trillion parameters
and uses 49 billion per token, 3% of them.

Older designs had a few big experts; DeepSeek's have hundreds of small ones,
plus a **shared expert** that every token uses. Small experts allow more
combinations (8 of 256 can be chosen in about 4 · 10¹⁴ ways), so each token
gets a team put together for it. The shared expert takes the common work, so
that the others needn't all learn it.

To run the layer with 16 small experts and a shared one, and to count the teams, save it as `python/mine/moe.py`:

```python
import numpy as np
from math import comb
from attend import softmax

rng = np.random.default_rng(0)
N, K, d, f = 16, 3, 16, 32                       # experts, chosen per token, width, hidden width
route = rng.standard_normal((d, N))
up, down = rng.standard_normal((N + 1, d, f)) / 4, rng.standard_normal((N + 1, f, d)) / 6
expert = lambda i, h: np.maximum(h @ up[i], 0) @ down[i]         # expert N is the shared one

def layer(h, skip):
    s = softmax(h @ route)
    chosen = np.argsort(-s)[:K]
    gate = np.where(np.isin(np.arange(N), chosen), s, 0)         # zero for the experts not chosen
    out = h + expert(N, h)
    for i in (chosen if skip else range(N)):                     # skip: never run the others
        out = out + gate[i] * expert(i, h)
    return out, tuple(sorted(chosen))

tokens = rng.standard_normal((1000, d))
teams = {layer(h, True)[1] for h in tokens}
gap = max(abs(layer(h, True)[0] - layer(h, False)[0]).max() for h in tokens[:100])
print(f"experts run per token: {K + 1} of {N + 1}; same output as running all of them: {gap < 1e-12}")
print(f"1000 tokens used {len(teams)} of the {comb(N, K)} possible teams of {K}")
print(f"choosing 8 of 256 experts: {comb(256, 8):.1e} teams")
```

```
$ uv run mine/moe.py
experts run per token: 4 of 17; same output as running all of them: True
1000 tokens used 327 of the 560 possible teams of 3
choosing 8 of 256 experts: 4.1e+14 teams
```

A token runs 4 of the 17 experts: its 3 and the shared one. The output is the same as when all 16 run and the unchosen ones get a gate of 0, which is why skipping them is allowed. Of the 560 possible teams of 3, 1,000 tokens use 327; with 8 of 256, a team can be picked in 4.1 · 10¹⁴ ways, the number above.

### The rich get richer

The router is trained along with the experts, which sets up a loop. An expert
that is chosen often gets more gradient, becomes better, and is chosen more
often still, while the rest stay untrained. The imbalance hurts speed as well:
the experts are spread over different GPUs, and every GPU waits for the busiest
one.

The older cure is an extra loss that punishes imbalance. It works, but its
gradient pulls the model away from the job it is trained for, which is
predicting text. DeepSeek-V3 uses something simpler. Each expert has a bias b
that counts only when choosing:

    chosen = the K largest of s_i + b_i
    g_i    = from s_i alone

After every step, lower b a little for the experts that had too many tokens, and
raise it for those that had too few. This works like a thermostat, which
compares a room's temperature with its setting and turns the heating up or
down: the temperature is the expert's load, the setting is an even share, and
the heating is b. No gradient passes through b.

### Experts that do nothing

Some tokens are predictable (the end of a long name you have already seen, for
instance) and need little work, and LongCat's answer is to let them take less.
It puts **zero-computation experts** in the router's list: they return their
input unchanged and cost nothing. A token that picks 12 experts and gets 4 of
those computes only 8. LongCat-Flash activates between 18.6 and 31.3 billion
parameters depending on the token, 27 on average, and the same balancing bias
sets that average.

## Build it: a router that balances itself

Save as `python/mine/experts.py`. It has 16 real experts and 8 free ones (the
zero-computation kind), and picks 3 per token. I left the experts' insides out,
since they don't matter for balance:

```python
import numpy as np
from attend import softmax

rng = np.random.default_rng(0)
# real experts, free ones, chosen per token, width
N, Z, K, d = 16, 8, 3, 16
route = rng.standard_normal((d, N + Z))          # the router: one column per expert
drift = rng.standard_normal(d)                   # what the tokens have in common

def tokens(n):
    return rng.standard_normal((n, d)) + drift

def choose(x, b):
    # affinity of each token to each expert
    p = softmax(x @ route / 2)
    # the bias decides who is chosen ...
    chosen = np.argsort(-(p + b), axis=1)[:, :K]
    # ... and the weight ignores it
    return chosen, np.take_along_axis(p, chosen, axis=1)

def load(chosen):
    return np.bincount(chosen.ravel(), minlength=N + Z) / len(chosen)

b = np.zeros(N + Z)
# real experts per token, on average
want = 2.0
for step in range(5001):
    chosen, g = choose(tokens(1024), b)
    share = load(chosen)                         # tokens per expert, as a fraction
    if step in (0, 500, 5000):
        real = (chosen < N).sum(axis=1)
        print(f"step {step:4}: busiest expert {share[:N].max():.2f}, idlest {share[:N].min():.2f}"
              f" (even: {want / N:.3f});  real experts per token {real.mean():.2f},"
              f" from {real.min()} to {real.max()}")
    # below its share: up; above it: down
    b[:N] += 0.002 * (want / N - share[:N])
```

```
$ uv run mine/experts.py
step    0: busiest expert 0.81, idlest 0.00 (even: 0.125);  real experts per token 2.27, from 0 to 3
step  500: busiest expert 0.45, idlest 0.11 (even: 0.125);  real experts per token 2.38, from 0 to 3
step 5000: busiest expert 0.14, idlest 0.11 (even: 0.125);  real experts per token 2.05, from 0 to 3
```

At step 0 one expert gets 81% of the tokens and another gets none, because the
tokens have something in common (`drift`), as real text does. By step 5000 the
biases have brought every real expert to between 11% and 14%, around the even
12.5%. The real experts per token come down to the 2 that `want` asks for, while
any single token still gets anywhere from 0 to 3.

<!-- figure: expert-load | The share of tokens each of the 16 real experts receives, before and after balancing (solid), and the free ones (outlined). The free ones have no bias, so nothing evens them out. -->

With a step of 0.01 instead of 0.002 the load never settles, because each
correction overshoots. Chapter 2 met the same problem with too large a learning
rate; here it turns up without any gradient at all.

## Four streams instead of one

Now the wires between blocks. Since 2015, a block has added its output to its
input:

    x ← x + F(x)

The plus sign keeps gradients alive through many layers, because the derivative
of x with respect to x is 1. It also means that every layer reads from and
writes into the same single vector, the one residual stream.

**Hyper-connections** widen that stream. Keep n copies of it (usually 4) as the
rows of a matrix X, and let every layer mix three times:

    X ← B X + C F(A X)

A (1 × n) blends the streams into the one input the block reads. C (n × 1) says
how much of the output each stream gets. B (n × n) mixes the streams with each
other. The block itself is unchanged, and so is its cost.

<!-- figure: streams | Hyper-connections. A gathers the four streams into the block's one input, C distributes its output, and B mixes the streams with each other. An ordinary residual connection is the top line alone, without B. -->

Of the three, B is the dangerous one, because a signal from the first layer is
multiplied by every B on the way up:

    X_60 = B_60 · … · B_2 · B_1 · X_0 + …

This is chapter 5's product of Jacobians, and the gradient meets the same
product on its way down. If each B amplifies a little, 60 of them amplify
enormously: in DeepSeek's 27-billion-parameter test, the **gain** (how far the
product can stretch a signal) reached about 3,000.

DeepSeek's fix is **mHC**, manifold-constrained hyper-connections: allow only
matrices B whose entries are positive and whose rows and columns each sum to 1.
Such a matrix is called **doubly stochastic**. Each output is an average, so
nothing grows; each input is fully handed on, so the total is kept. And the
product of two such matrices is doubly stochastic again, so the guarantee holds
at any depth.

A learned matrix is forced into that shape with **Sinkhorn's algorithm**: make
the matrix positive with exp, divide each column by its sum, then each row by
its sum, and repeat. In the program below it takes five lines. Every step is
differentiable, so the gradient flows straight through.

## Build it: Sinkhorn, and sixty layers

Save as `python/mine/hyper.py`. The gain is the most a matrix can stretch any
vector (its largest singular value):

```python
import numpy as np

def sinkhorn(z, rounds=20):
    """Any square matrix of numbers -> positive, every row and column summing to 1."""
    m = np.exp(z)
    for _ in range(rounds):
        m /= m.sum(axis=0, keepdims=True)
        m /= m.sum(axis=1, keepdims=True)
    return m

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    rng = np.random.default_rng(0)
    m = sinkhorn(rng.standard_normal((4, 4)))
    print(m, " rows", m.sum(axis=1), " columns", m.sum(axis=0))
    free, held = np.eye(4), np.eye(4)
    print("layers   largest gain, free   largest gain, doubly stochastic")
    for layer in range(1, 61):
        z = rng.standard_normal((4, 4))
        # near the identity, but nothing holds it there
        free = (np.eye(4) + 0.2 * z) @ free
        held = sinkhorn(4 * np.eye(4) + z) @ held
        if layer in (1, 10, 30, 60):
            print(f"{layer:6}{np.linalg.norm(free, 2):19.2f}{np.linalg.norm(held, 2):26.2f}")
    print("60 held layers, multiplied:")
    print(held)
```

```
$ uv run mine/hyper.py
[[0.38 0.17 0.29 0.16]
 [0.14 0.2  0.39 0.27]
 [0.37 0.12 0.18 0.34]
 [0.11 0.51 0.14 0.23]]  rows [1. 1. 1. 1.]  columns [1. 1. 1. 1.]
layers   largest gain, free   largest gain, doubly stochastic
     1               1.32                      1.00
    10               2.45                      1.00
    30               2.82                      1.00
    60              59.71                      1.00
60 held layers, multiplied:
[[0.25 0.24 0.25 0.25]
 [0.25 0.25 0.25 0.25]
 [0.25 0.24 0.25 0.25]
 [0.25 0.24 0.25 0.25]]
```

<!-- figure: gain | The largest gain after each layer, for these random matrices. Note the logarithmic scale. -->

By layer 60 the free product can stretch a vector 59.71 times, while the doubly
stochastic one still stretches nothing beyond 1.00. These matrices are random
rather than trained, so only the shape of the result carries over to a real
model: free products drift, and constrained ones can't.

The price is in the last four lines of output. After 60 layers all entries are
near 0.25, which means every stream has become the average of the four and
whatever told them apart at the bottom is gone. The streams stay useful because
each layer writes something new into them through C, and a model can also learn
a B close to the identity, which mixes slowly.

In V4 the numbers in A, B and C aren't fixed: a small layer computes them for
each token from X. DeepSeek measured 6.7% more training time for n = 4.

## Predicting more than one token

A model learns to predict the next token. **Multi-token prediction** (MTP) adds
a small extra block that predicts the one after it, which changes what the
model learns and, as a bonus, how fast it can write. In DeepSeek-V3 that block
reads the main model's last hidden vector h_t and the embedding of the next
token:

    h' = M [norm(h_t) ; norm(embed(token t+1))]
    logits for token t+2 = head(block(h'))

Here [a ; b] puts two vectors end to end, and M is a learned matrix. The extra
block shares the embedding and the output layer with the main model. In
training it adds a signal, since h_t must now also be useful for what comes
after the next token. When the model generates text, the block is a free source
of guesses at the token after next.

## Build it: guess, then check

A guess is worth a lot because of chapter 22's arithmetic: reading the weights
was the cost of a token, and running the model on 5 tokens at once reads them
only once. So if someone hands the big model 5 likely tokens, it can check all
of them for about the price of one. That is **speculative decoding**: a small
model drafts cheaply, and the big one checks the drafts.

The one rule is that a wrong guess must not change what the model writes. Let p
be the big model's probabilities and q the small one's. For each drafted token
x:

    accept x with probability  min(1, p(x) / q(x))
    if rejected, draw from     max(p − q, 0), normalized, and stop

To see that this rule is exact, count the two ways token x can come out.
Drafted and accepted:

    q(x) · min(1, p(x) / q(x)) = min(p(x), q(x))

Or after a rejection, which adds exactly max(p(x) − q(x), 0). A rejection
happens with probability Σ (q − min(p, q)) = 1 − Σ min(p, q), and that is also
the number we normalized by, since Σ max(p − q, 0) = Σ (p − min(p, q)) =
1 − Σ min(p, q); the two cancel. Together, min(p(x), q(x)) +
max(p(x) − q(x), 0) = p(x).

<!-- figure: speculate | The big model's probabilities and the small one's, for one position. The overlap is accepted. The part the draft doesn't cover is where rejected tokens are drawn again. -->

The program below tries the rule on two real models of the next letter, both
counted from *A Tale of Two Cities* (chapter 22's download): the big one has
read the whole book, the small one only its first 2%. Each is a table of letter
pairs, as in chapter 17, over the 26 letters and a space. Save as
`python/mine/draft.py`:

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://www.gutenberg.org/cache/epub/98/pg98.txt"     # A Tale of Two Cities, as in chapter 22
data = Path(__file__).with_name("pg98.txt")
if not data.exists():
    urlretrieve(URL, data)
book = data.read_text(encoding="utf-8-sig").split("*** START")[1].split("*** END")[0].lower()
letters = " abcdefghijklmnopqrstuvwxyz"                         # everything else becomes a space
ids = np.array([letters.find(c) if c in letters else 0 for c in book])
V = len(letters)

def pairs(ids):
    """A model of the next letter given the last one: counted pairs, row by row."""
    counts = np.full((V, V), 0.5)
    np.add.at(counts, (ids[:-1], ids[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)

big = pairs(ids)                                 # has read the whole book
small = pairs(ids[: len(ids) // 50])             # has read the first 2% of it
rng = np.random.default_rng(0)

def step(last, G):
    """Draft G tokens with the small model, check them with one run of the big one."""
    guesses, before = [], last
    for _ in range(G):
        guesses.append(int(rng.choice(V, p=small[before])))
        before = guesses[-1]
    out = []
    for guess in guesses:
        p, q = big[last], small[last]
        # accept with probability min(1, p / q)
        if rng.random() < p[guess] / q[guess]:
            out.append(guess)
            last = guess
        # draw from what the draft leaves uncovered
        else:
            rest = np.maximum(p - q, 0)
            return out + [int(rng.choice(V, p=rest / rest.sum()))]
    # all accepted: one more for free
    return out + [int(rng.choice(V, p=big[last]))]

if __name__ == "__main__":
    for G in (1, 3, 5):
        text, runs = [0], 0
        while len(text) < 100000:
            text += step(text[-1], G)
            runs += 1
        print(f"{G} drafted: {(len(text) - 1) / runs:.2f} tokens per run of the big model")
    text = np.array(text)
    t = letters.index("t")
    after = np.bincount(text[1:][text[:-1] == t], minlength=V)
    top = np.argsort(-big[t])[:5]
    print("after 't':               ", "  ".join(f"{letters[i]!r}" for i in top))
    print("big model                ", "  ".join(f"{big[t, i]:.3f}" for i in top))
    print("what we generated        ", "  ".join(f"{after[i] / after.sum():.3f}" for i in top))
    print("small model              ", "  ".join(f"{small[t, i]:.3f}" for i in top))
```

```
$ uv run mine/draft.py
1 drafted: 1.90 tokens per run of the big model
3 drafted: 3.43 tokens per run of the big model
5 drafted: 4.65 tokens per run of the big model
after 't':                'h'  ' '  'o'  'e'  'i'
big model                 0.339  0.265  0.109  0.080  0.055
what we generated         0.327  0.275  0.112  0.082  0.058
small model               0.390  0.200  0.085  0.106  0.053
```

With five guesses, the big model runs once per 4.65 tokens. And the text has the
big model's probabilities, up to sampling noise, even though the small model's
are visibly different: after a t the big model writes h with probability 0.339,
the generated text has it 0.327 of the time, and the small model would have
said 0.390. A bad draft costs speed and leaves the text's distribution alone.

How many tokens does a run give? If each guess is accepted with probability α,
the first guess survives with probability α, the first two with α², and so on.
Every run also ends with one token of the big model's own (the redraw after a
rejection, or the free one when all guesses pass), so G guesses give
1 + α + α² + … + α^G tokens on average:

    (1 − α^(G+1)) / (1 − α)     tokens per run

More guesses help less and less, because one rejection throws away every guess
after it: in the program, going from 1 guess to 3 added 1.53 tokens per run, and
going from 3 to 5 added only 1.22. There, a guess is accepted 89.9% of the time
on average, Σ min(p, q) weighted by how often each letter comes before, and the
formula gives 1.90, 3.43 and 4.67 tokens per run, against the 1.90, 3.43 and
4.65 measured. DeepSeek-V3's MTP block drafts one token and
is right 85% to 90% of the time, for which the formula gives 1.85 to 1.9 tokens
per run; DeepSeek reports 1.8 times the speed. LongCat-2.0 drafts 3 tokens.
DeepSeek-V4.1-Flash replaced MTP with a separate drafter of 5, which also
estimates how sure it is, so that weak guesses aren't checked.

To check the formula against a simulation, and to see how far more guesses can go, save it as `python/mine/accept.py`:

```python
import numpy as np

def per_run(alpha, guesses):
    """Tokens one run of the big model gives, when each guess passes with probability alpha."""
    return (1 - alpha ** (guesses + 1)) / (1 - alpha)

def simulate(alpha, guesses, runs=100000, seed=0):
    passes = np.random.default_rng(seed).random((runs, guesses)) < alpha
    accepted = np.where(passes.all(axis=1), guesses, np.argmin(passes, axis=1))
    return (accepted + 1).mean()                 # the accepted guesses, and one token of the big model

if __name__ == "__main__":
    print("alpha  guesses  formula  simulated")
    for alpha in (0.85, 0.9):
        for guesses in (1, 3, 5, 10):
            print(f"{alpha:5}{guesses:8}{per_run(alpha, guesses):9.2f}{simulate(alpha, guesses):10.2f}")
        print(f"{alpha:5}   limit{1 / (1 - alpha):9.2f}")
```

```
$ uv run mine/accept.py
alpha  guesses  formula  simulated
 0.85       1     1.85      1.85
 0.85       3     3.19      3.19
 0.85       5     4.15      4.15
 0.85      10     5.55      5.55
 0.85   limit     6.67
  0.9       1     1.90      1.90
  0.9       3     3.44      3.44
  0.9       5     4.69      4.69
  0.9      10     6.86      6.86
  0.9   limit    10.00
```

The simulation draws each guess's acceptance on its own and counts what a run produces; it agrees with the formula to the two digits printed. Ten guesses at α = 0.85 give 5.55 tokens a run, and no number of guesses gets past the limit, 1/(1 − α) = 6.67.

<!-- figure: c24-accept | Tokens per run of the big model against the number of guesses, for two acceptance rates. Each curve flattens toward its limit, 1/(1 − α). -->

## Looking things up

Chapter 17's first language model was a table that counted what follows what,
and the last idea in this chapter puts such a table back inside a large model.
A network spends whole layers recognizing that three tokens form a name; a table
does it in one read.

**Engram**, in DeepSeek-V4.1-Flash, hashes the last 2, 3 and 4 tokens (the
**n-grams** that end at the current token) and uses each hash as a row number in
a large table of learned vectors. The result joins the stream at two layers. The
tables hold 196 billion parameters, of which a token touches a few rows;
LongCat-2.0 has 135 billion parameters of the same kind. Different n-grams can
fall in the same row, but with several hashes per n-gram a full collision is
unlikely.

To count collisions, hash the 2-, 3- and 4-grams of a short text into a table of 256 rows; save it as `python/mine/engram.py`:

```python
import hashlib

text = "the tape is data and the data is on the tape and the tape is read in reverse " * 4
ROWS = 256                                       # rows in the table of learned vectors

def rows(gram, hashes):
    return tuple(int.from_bytes(hashlib.blake2b(f"{h}:{gram}".encode(), digest_size=4).digest()) % ROWS for h in range(hashes))

grams = sorted({text[i - n:i] for n in (2, 3, 4) for i in range(n, len(text) + 1)})
print(f"{len(grams)} different 2-, 3- and 4-grams, {ROWS} rows")
for hashes in (1, 2, 3):
    mine = {g: rows(g, hashes) for g in grams}
    touched = [set(r) for r in mine.values()]
    some = sum(any(set(r) & set(o) for o in touched if o is not t) for r, t in zip(mine.values(), touched))
    same = sum(list(mine.values()).count(r) > 1 for r in mine.values())
    print(f"{hashes} per n-gram: {some} share a row with another n-gram, {same} have exactly the same rows as another")
```

```
$ uv run mine/engram.py
124 different 2-, 3- and 4-grams, 256 rows
1 per n-gram: 50 share a row with another n-gram, 50 have exactly the same rows as another
2 per n-gram: 103 share a row with another n-gram, 0 have exactly the same rows as another
3 per n-gram: 122 share a row with another n-gram, 0 have exactly the same rows as another
```

With one hash per n-gram, 50 of the 124 n-grams have exactly the same row as another, and the model can't tell them apart. With two, 103 share one of their rows with another n-gram, but none shares both; with three, none shares all three. The table is small so that collisions show: a real one has far more rows than a text has n-grams.

That makes three ways of having many parameters and using few of them per
token: experts choose by content, attention chooses by similarity, and a table
chooses by exact match.

## Seven models compared

From the config files and reports, as of December 2026 (a table like this ages
faster than anything else in the book):

| model | attention | experts: chosen of total | streams | drafts |
|---|---|---|---|---|
| Llama 3.1 8B | GQA | none | 1 | none |
| Qwen3.5-0.8B (chapter 26) | gated delta, full every 4th layer | none | 1 | 1 |
| DeepSeek-V3 | MLA | 8 of 256, + 1 shared | 1 | 1 |
| Kimi K2 | MLA | 8 of 384, + 1 shared | 1 | none |
| DeepSeek-V3.2 | MLA + DSA | 8 of 256, + 1 shared | 1 | 1 |
| LongCat-2.0 | MLA + LSA | 12 of 768 + 128 free | 1 | 3 |
| DeepSeek-V4-Pro | blocks of 4 and 128 | 6 of 384, + 1 shared | 4 | 1 |

The rest of the block has hardly moved since chapter 19: RMSNorm, SwiGLU, RoPE
and a residual stream, which DeepSeek-V4-Pro, alone among these seven, has
widened to four.

## Warm-ups

On paper (P) and in the Python interpreter (I).
[Answers](answers.md#chapter-24).

- **P1.** A layer has 64 experts and picks 4 per token. What is an even share? One expert got
  10% of the tokens. With a step of 0.002, as in `experts.py`, how does its bias change?
- **P2.** Two streams hold 2 and 0. Each layer mixes them with
  B = ((0.9, 0.1), (0.1, 0.9)). What do they hold after one layer? After very many?
- **P3.** Guesses are accepted with probability 0.8, and three are drafted. How many tokens
  does a run of the big model give? If drafting one token costs a tenth of a
  big run, how much faster is it than plain decoding?
- **I1.** p = (0.5, 0.3, 0.2) and q = (0.2, 0.3, 0.5). How often is a draft accepted, and what is
  drawn after a rejection? Check that the two ways add up to p.

## Exercises

1. Run `experts.py` with steps of 0.01 and 0.05, and print the load every 500
   steps. Then shrink the step over time, as chapter 21 does with the learning
   rate.
2. Set `want` to 1 and to 2.8. What happens to the spread between tokens?
3. In `hyper.py`, replace `4 * np.eye(4)` by zeros. After how many layers are
   the streams equal? What if it is 8?
4. Backpropagate through `sinkhorn` with chapter 5's engine, or by finite
   differences, and learn the 4 × 4 matrix closest to a given one.
5. In `draft.py`, make the small model worse (let it read the first 0.1% of the
   book) and find the best number of guesses if a draft costs a tenth of a big
   run.
6. Break the acceptance rule: accept whenever the guess is the big model's
   favourite token, and otherwise write the favourite. What does the text's
   distribution become? When would you want that?

## Further reading

- Fedus, Zoph and Shazeer, "Switch transformers: scaling to trillion parameter models with simple and efficient sparsity", JMLR 2022. <https://arxiv.org/abs/2101.03961>
- Lepikhin et al., "GShard: scaling giant models with conditional computation and automatic sharding", 2020. <https://arxiv.org/abs/2006.16668>
- Dai et al., "DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models", 2024. Small experts and shared ones. <https://arxiv.org/abs/2401.06066>
- Wang et al., "Auxiliary-loss-free load balancing strategy for mixture-of-experts", 2024. The thermostat. <https://arxiv.org/abs/2408.15664>
- Meituan LongCat team, "LongCat-Flash technical report", 2025. Experts that do nothing. <https://arxiv.org/abs/2509.01322>
- Zhu et al., "Hyper-connections", 2024. <https://arxiv.org/abs/2409.19606>
- Xie et al., "mHC: manifold-constrained hyper-connections", 2025. <https://arxiv.org/abs/2512.24880>
- Gloeckle et al., "Better & faster large language models via multi-token prediction", 2024. <https://arxiv.org/abs/2404.19737>
- Leviathan, Kalman and Matias, "Fast inference from transformers via speculative decoding", ICML 2023. The proof and the formulas. <https://arxiv.org/abs/2211.17192>
- Chen et al., "Accelerating large language model decoding with speculative sampling", 2023. The same idea, found independently. <https://arxiv.org/abs/2302.01318>
- Cheng et al., "DSpark: confidence-scheduled speculative decoding with semi-autoregressive generation", 2026. <https://arxiv.org/abs/2607.05147>
- Cheng et al., "Conditional memory via scalable lookup: a new axis of sparsity for large language models", 2026. Engram. <https://arxiv.org/abs/2601.07372>
- DeepSeek-AI, "DeepSeek-V4: towards highly efficient million-token context intelligence", 2026, and its [PyTorch code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py). <https://arxiv.org/abs/2606.19348>
- [LongCat-2.0's model page](https://huggingface.co/meituan-longcat/LongCat-2.0).
