# 20. Building a transformer from ops

**Read:** the transformer ops and their VJPs, their kernels
(`gpu/kernels/rmsnorm.comp`, `softmax.comp`, `rope.comp`, `embed.comp`,
`cross_entropy.comp`, and `silu` in `elementwise.comp`), then the model, and its
training, `python/examples/transformer.py` (in Python only).
**Run:** `cd python && uv run examples/transformer.py`

Read it in either language; the two match node for node.

- **Lean:** [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean) (from `silu` on); [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean); [`LeanGrad/Transformer.lean`](../LeanGrad/Transformer.lean) (`shapes`, `build`)
- **Python:** [`python/src/leangrad/tape.py`](../python/src/leangrad/tape.py) (from `silu` on); [`python/src/leangrad/autodiff.py`](../python/src/leangrad/autodiff.py); [`python/src/leangrad/transformer.py`](../python/src/leangrad/transformer.py) (`shapes`, `build`)

Chapter 19 drew the transformer. This chapter builds one from the tape's ops,
checks it, and trains it on this book, which was the most convenient text I had
to hand.

## The ops

| op | maths | its VJP |
|---|---|---|
| `embed E ids` | row t = E[ids[t]] | `embedBack`: scatter-add g's rows into the rows they came from |
| `rmsnorm a` | x / √(mean(x²) + ε), per row | `rmsnormBack`: r·g − r³·x·(g·x)/n |
| `rope ±1 a` | rotate column pairs by position-dependent angles | `rope ∓1`: rotate back |
| `matmul`, `matmulNT` | q·kᵀ, p·v, projections | chapter 16 |
| `causalSoftmax a` | softmax over columns ≤ row | `softmaxBack`: s ⊙ (g − Σ g·s) |
| `silu a` | x·σ(x) | `siluBack`: g·σ(x)(1 + x(1 − σ(x))) |
| `crossEntropy logits ids` | −log softmax(row)[ids[t]] | `crossEntropyBack`: (softmax − onehot)·g |

In the VJPs, g is the gradient arriving from above, s the softmax's output, n
the length of a row, and r = 1/√(mean(x²) + ε) the factor by which RMSNorm
multiplies a row.

Each op has a CPU reference, a GPU kernel (row-wise ones use one workgroup per
row; `rows.glsl`), and a gradient check in `lake exe check` and in the Python
tests. The derivatives are hand-written ops of their own, like `sigmoidBack`,
instead of compositions of smaller ops, which makes each one a single kernel and
lets it be numerically safe. (Softmax composed from exp, sum and divide would
overflow without the max-subtraction trick.)

To check three of the table's VJPs against nudging, save it as `python/mine/ops.py`:

```python
import numpy as np
from leangrad import Tape
from leangrad.gradcheck import numeric_grad

rng = np.random.default_rng(0)
x, g = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))   # an input, and the gradient from above
sigma = lambda x: 1 / (1 + np.exp(-x))

def softmax_rows(x):
    e = np.where(np.tril(np.ones((4, 4))) == 1, np.exp(x - x.max()), 0)
    return e / e.sum(axis=1, keepdims=True)

def rmsnorm_back(x, g):
    r = 1 / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + 1e-5)
    return r * g - r ** 3 * x * (g * x).sum(axis=1, keepdims=True) / x.shape[1]

def softmax_back(x, g):
    s = softmax_rows(x)
    return s * (g - (g * s).sum(axis=1, keepdims=True))

table = {"silu": lambda x, g: g * sigma(x) * (1 + x * (1 - sigma(x))),
         "rmsnorm": rmsnorm_back, "causal_softmax": softmax_back}
for op, formula in table.items():
    t = Tape()
    a = t.param("a", x.shape)
    loss = t.sum(t.mul(getattr(t, op)(a), t.input("g", x.shape)))   # so that dL/d(output) is g
    gap = abs(formula(x, g) - numeric_grad(t, loss, {"a": x, "g": g}, "a")).max()
    print(f"{op:15} largest gap between the table's VJP and nudging: {'below 1e-8' if gap < 1e-8 else gap}")
```

```
$ uv run mine/ops.py
silu            largest gap between the table's VJP and nudging: below 1e-8
rmsnorm         largest gap between the table's VJP and nudging: below 1e-8
causal_softmax  largest gap between the table's VJP and nudging: below 1e-8
```

Each VJP is the table's formula written in numpy, with `g` standing for the gradient from above (the loss multiplies the output by `g` and sums, so that ∂loss/∂output is `g`). All three agree with the central differences of chapter 6 to better than 1e-8.

## Build it: a model that copies

Before the full model, I want the smallest one that shows what attention is
*for*. The task is a memory game: read 8 random tokens, then the same 8 again.
Nothing can predict the first half; the second half is predictable, but only
to a model that looks back. Save as `python/mine/copycat.py`:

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

The first line is the cost of guessing uniformly among 8 tokens, ln 8 = 2.08
nats. Without attention the model is a bigram table, and it stays at that level
on both halves (a little worse, in fact). With one attention layer it still
can't predict the random tokens, which is reassuring, but the repeated half
drops to 0.20 nats, a probability of about 0.8 for the right token. Nobody told
it that the pattern has length 8. It learned to look 7 positions back, which
RoPE lets it express: with RoPE (chapter 19), the score between two positions
depends on the distance between them.

Try other seeds before you believe a result like this; I tried five. The
repeated half ended at 0.20, 0.90, 0.25, 0.21 and 0.90, always far below
guessing, but two of the runs got only part of the way in 1,500 steps.

A language model's knack for picking up a pattern from its prompt begins with
this mechanism: a name from the first paragraph can come back in the third
because attention can go back and fetch it. (Olsson et al., in the further
reading, found heads that do this kind of copying inside real language models.)

## The full model

`transformer.py` builds a Llama/Qwen-shaped model from those ops, in the order
chapter 19 drew it:

- the embedding;
- in each block, RMSNorm, multi-head causal attention with RoPE and a residual
  add, then RMSNorm, the SwiGLU feed-forward layer and a second residual add;
- at the end, RMSNorm, the output layer and the cross-entropy.

I allowed myself one simplification: multi-head attention adds the heads'
projected outputs instead of concatenating them, which computes the same
function and saves writing a concatenation op.

The default model has d = 64, 4 heads, 2 blocks and a feed-forward width of
128, about 100k parameters in all, and it reads sequences of 128 characters.
Its tape has 338 nodes, which the planner turns into 296 dispatches on 97
dependency levels (so 96 barriers); the four heads of a block land on the same
levels and run side by side.

## The checks before training

Nothing gets trained until the model has passed a whole-model gradient check
and a comparison of the GPU against the CPU. The gradient check uses a tiny
configuration (d = 8, 1 block, 6 tokens) and spends two forward passes on every
parameter entry (the central differences of chapter 6), to compare against the
tape's gradients; expect the largest relative error to be about 1e-10. The
second check runs the real configuration on the GPU and on the CPU and compares
the loss and every gradient, where about 1e-7 is what to expect.

## Training, line by line

There is nothing to type here. Open `python/examples/transformer.py` next to
the book and read `main` from top to bottom along with the text; the excerpts
are the real code, minus some lines and comments.

### From text to numbers

```python
text = corpus()
chars = tf.Chars(text)
data = chars.encode(text)
split = int(len(data) * 0.9)
train, val = data[:split], data[split:]
```

`corpus` joins this book, the Lean engine and the GPU kernels into one long
string: about 356,000 characters, 164 of them distinct, when the results below
were measured. The book has grown since, so your run will report a longer
string and a few more distinct characters, and your losses won't match mine
exactly. (The model you are about to train will, among other things, read this
sentence.) `Chars` numbers the distinct characters (the
character-level tokens of chapter 18), and `encode` turns the string into an
array of those numbers. That array is the whole data set, and nobody had to
label any of it: the right answer at every position is the character that
comes next, which the text supplies for free.

The last 10% is set aside as validation text (chapter 1). The model never
trains on it, so its loss there says whether it learned something about text in
general or only about the text it saw.

### The parameters

```python
cfg = tf.Config(vocab=len(chars.alphabet))
params = tf.init(cfg, rng)
```

The model is a dictionary of matrices filled with random numbers, and training
changes those numbers and nothing else. Here is every one of them:

| part | shapes | numbers |
|---|---|---:|
| embedding | 164 × 64 | 10,496 |
| attention, per block | 4 heads, each three 64 × 16 (q, k, v) and one 16 × 64 (o) | 16,384 |
| feed-forward, per block | two 64 × 128, one 128 × 64 | 24,576 |
| two blocks | 2 × (16,384 + 24,576) | 81,920 |
| output layer | 64 × 164 | 10,496 |
| **total** | | **102,912** |

More than half of each block is feed-forward: 24,576 of its 40,960 numbers,
against 16,384 for attention.

To count the parameters and the tape's nodes yourself, save it as `python/mine/params.py`:

```python
from math import prod
from leangrad import Tape, grad
from leangrad import transformer as tf

cfg = tf.Config(vocab=164)
size = {name: prod(shape) for name, shape in tf.shapes(cfg).items()}
count = lambda start: sum(n for name, n in size.items() if name.startswith(start))
print(f"{'embedding':22}{size['embed']:>9,}")
print(f"{'attention, per block':22}{count('l0.h'):>9,}")
print(f"{'feed-forward, per block':22}{count('l0.w'):>9,}")
print(f"{'output layer':22}{size['out']:>9,}")
print(f"{'total':22}{sum(size.values()):>9,}")

t = Tape()
_, loss, p = tf.build(t, cfg, 128)
forward = len(t.nodes)
grad(t, loss, list(p.values()))
print(f"a tape for 128 tokens: {forward} nodes forward, {len(t.nodes)} with the backward pass")
```

```
$ uv run mine/params.py
embedding                10,496
attention, per block     16,384
feed-forward, per block   24,576
output layer             10,496
total                   102,912
a tape for 128 tokens: 152 nodes forward, 338 with the backward pass
```

The counts are the table's. The 338 nodes are the whole tape for 128 tokens once `grad` has added the backward pass; the forward pass alone is 152.

The size of the random numbers matters. `init` draws each matrix with a spread
of 1/√rows, so that multiplying by it neither grows nor shrinks a typical
vector. (The embedding is looked up, not multiplied by, and gets a spread of 1.)
The matrices that write into the residual stream (`o` and `w2`) start smaller
still, so at first the blocks barely disturb the stream, and gradients have a
clear path through it (chapter 19).

### One tape, compiled once

```python
logits, loss, nodes = tf.build(t, cfg, T)
grads = grad(t, loss, [nodes[k] for k in names])
step_tape = Compiled(gpu, t, [loss, *grads])
```

These three lines are Parts I and II of this book. `build` records the model on
a tape, without computing anything. `grad` extends the tape with the backward
pass (chapter 5). `Compiled` plans the whole tape as GPU work (chapter 13) and
asks for the loss and one gradient per matrix.

All of this happens before the first step and never again: the shapes don't
change, so every later step reuses the same plan with other numbers in its input
buffers.

### One window, 128 predictions

```python
s = rng.integers(0, len(source) - T - 1)
return {"ids": source[s:s + T], "targets": source[s + 1:s + T + 1]}
```

`window` cuts a window of T = 128 characters out of the text at a random place,
and the targets are the same window moved on by one character. If the text
there is `the tape`, then:

| the model has read | it must predict |
|---|---|
| `t` | `h` |
| `th` | `e` |
| `the` | a space |
| `the` and a space | `t` |

One window of 128 characters therefore holds 128 predictions, made in one pass.
Without the causal mask (chapter 19) this would be cheating; with it, the row
that predicts character 50 can't see character 50. The loss is the average of
the 128 cross-entropies.

### One training step

```python
step_tape.write(params)
for _ in range(opts.batch):
    step_tape.write(window(train))
    out = step_tape.run()
    for k, g in zip(names, out[1:]):
        total[k] += g / opts.batch
```

One window is a noisy sample of the text; it may be all comments, or all
brackets. So a step runs 8 windows and averages their gradients. The tape only
holds one window, so the windows run one after the other while the script adds
up the results, which is called **gradient accumulation**. The outcome is the
same as with one tape eight times as large.

Now `total` says, for each of the 102,912 numbers, which way the loss goes when
that number grows. The script checks its length first:

```python
if norm > 1.0:
    total = {k: g / norm for k, g in total.items()}
```

Here `norm` is the length of the gradient, taken as one long vector, and if it
is longer than 1 the gradient is scaled to length 1. This is **gradient
clipping**: the direction stays the same, and one strange batch can't throw the
model far. Next comes this step's learning rate:

```python
warm = min(1.0, step / 30)
lr = opts.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / opts.steps)))
```

The rate warms up in a straight line over the first 30 steps, while a cosine
takes it down to a tenth of its peak by the last step. With the default
settings:

| step | learning rate | why |
|---:|---:|---|
| 1 | 0.0001 | Adam's averages (chapter 21) have seen one batch, so don't trust them yet |
| 30 | 0.0030 | the warmup is over: full speed |
| 300 | 0.0017 | halfway down the cosine |
| 600 | 0.0003 | small steps, to settle instead of bouncing around a minimum |

To get the table's rates from the formula, save it as `python/mine/schedule.py`:

```python
import math

def lr_at(step, peak=0.003, steps=600, warmup=30):
    warm = min(1.0, step / warmup)
    return peak * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))

if __name__ == "__main__":
    for step in (1, 30, 300, 600):
        print(f"step {step:3d}  learning rate {lr_at(step):.4f}")
    best = max(range(1, 601), key=lr_at)
    print(f"the highest rate is at step {best}: {lr_at(best):.4f}")
```

```
$ uv run mine/schedule.py
step   1  learning rate 0.0001
step  30  learning rate 0.0030
step 300  learning rate 0.0017
step 600  learning rate 0.0003
the highest rate is at step 30: 0.0030
```

The first four lines are the table. The rate peaks at step 30, where the warmup ends and the cosine begins, and falls to 0.0003, a tenth of the peak, at step 600.

<!-- figure: c20-schedule | The learning rate of chapter 20's run, step by step: a linear warmup over 30 steps, then half a cosine down to a tenth of the peak. The dots are the rows of the table. -->

Then `adam.step(params, total, lr)` moves every parameter against its gradient.
Adam runs on the CPU, in numpy, which is why the parameters are written to the
GPU at the start of every step. Chapter 21 builds Adam and explains what it is
for. Until then, read it as gradient descent (chapter 2) that picks a sensible
step size for each parameter.

That is the whole training algorithm, and nothing in it mentions words,
spelling or syntax: whatever the model knows about them at the end, it found on
its own, because knowing them lowered the loss.

600 steps of 8 windows of 128 characters are 614,400 predictions, so the model
sees each character of the training text about twice on average.

### Reading the loss

Step 0 in the results below shows a loss of 5.60, which is *worse* than
guessing: a uniform guess among 164 characters costs ln 164 = 5.10 nats. You
can predict that 5.60 before training, and it is worth the minute it takes. The
random model doesn't guess uniformly. Its scores are random numbers of about
unit size, so it starts out with strong opinions that have nothing to do with
the text, and being sure of the wrong character costs more than being unsure.
For normally distributed scores with variance 1, the extra cost is about ½ nat:
5.10 + 0.50 = 5.60. (The loss is −z_y + log Σ_j e^(z_j), as in chapter 17. The
right character's score z_y is 0 on average. The sum has 164 terms, and for
such scores the average of e^z is e^½, so the sum is about 164 · e^½ and its
logarithm about ln 164 + ½.) If your own model starts far above such an estimate, look for a
bug in the initialization before you train anything.

To measure the loss of a random model before any training, save it as `python/mine/untrained.py`:

```python
import numpy as np
from leangrad import Tape, cpu
from leangrad import transformer as tf

V, T = 164, 128
cfg = tf.Config(vocab=V)
rng = np.random.default_rng(0)
params = tf.init(cfg, rng)
t = Tape()
_, loss, _ = tf.build(t, cfg, T)
losses = []
for _ in range(10):
    seq = rng.integers(0, V, T + 1)              # the text does not matter: nothing has been learned
    out = cpu.run(t, {**params, "ids": seq[:-1], "targets": seq[1:]})
    losses.append(out[loss])
print(f"uniform guess      {np.log(V):.2f} nats")
print(f"random model       {np.mean(losses):.2f} nats")
print(f"guess plus a half  {np.log(V) + 0.5:.2f} nats")
```

```
$ uv run mine/untrained.py
uniform guess      5.10 nats
random model       5.61 nats
guess plus a half  5.60 nats
```

The estimate holds: ten windows give 5.61 nats, half a nat above the uniform guess. Random text does as well as real text here, because the model has learned nothing about either.

In the results table, the two loss columns measure different things. The
training loss comes from the 8 windows of that step alone, before its update.
The validation loss averages 20 random windows of the validation text, after
it. Both jump around (the validation loss by up to 0.15 between rows), so
compare trends rather than neighbouring rows.

A loss is easier to picture once you turn it back into a probability,
e^(−loss). The loss is an average of −log p, so this is the *geometric* average
of the probabilities: the average taken over their logarithms. At 5.10 the right
character gets 0.6% on average, and at 2.71 it gets 6.6%, eleven times as much.

### Writing with it

```python
row = evaluate.run()[1][len(window_ids) - 1] / temperature
p = np.exp(row - row.max())
context.append(int(rng.choice(cfg.vocab, p=p / p.sum())))
```

Training only ever taught the model to score the next character. To write, ask
for those scores, draw one character from them, append it, and ask again. The
script does this 400 times, starting from `-- `, a Lean comment.

The **temperature** divides the scores before the softmax. Below 1, likely
characters become likelier still and odd ones rarer, so sampling at 0.8 is a
little more conservative than sampling from the probabilities the model learned.

The tape has a fixed length, so the script fills the unused positions after the
text with zeros. The causal mask makes them harmless, since the row being read
can't see them. It is wasteful, though: every new character recomputes the
whole window, and chapter 22 is about not doing that.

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

Every edit to the book moves these numbers. I measured the table before writing
the walkthrough in this chapter, which added about 9,000 characters to the
corpus and, with them, moved the validation losses by up to 0.2 (the last one
from 2.71 to 2.77).

The model ends at 2.71 nats, against 5.10 for guessing (perplexity 15 instead
of 164), so it has learned real structure. Its validation loss stays well above
the training loss, though, and overfitting explains only part of the gap. The
validation text is the *last* 10% of the corpus, which is nearly all GLSL
kernels, while the model trained mostly on English prose and Lean. Holding out
every tenth block of 1,000 characters instead (exercise 5) brings the final
validation loss from 2.68 to 2.43; for a corpus that changes language from one
end to the other, as this one does, that is the split I'd use.

Here is a sample at temperature 0.8. It has word-like fragments ("leation",
"mone"), a few real words, a full stop followed by a capital letter and some
code punctuation ("a ="), but no meaning yet:

    -- Tach prot leation. For the mone the net on a a = thing i p

## Fill in the code

The learning-rate schedule of `mine/schedule.py`: a straight warm-up to the
peak, then half a cosine down to a tenth of it. The checks hold your
`lr_at` to the book's at every step.

```python exercise=schedule file=mine/ex_schedule.py
import math

def lr_at(step, peak=0.003, steps=600, warmup=30):
    """A linear warm-up to `peak` over `warmup` steps, times a cosine that falls
    from 1 at step 0 to 0.1 at `steps`."""
    warm = ___
    cosine = ___
    return peak * warm * cosine

if __name__ == "__main__":
    for step in (1, 30, 300, 600):
        print(f"step {step:3d}  learning rate {lr_at(step):.4f}")
```

```python check=schedule
import math
from ex_schedule import lr_at

def test_it_starts_small_and_warms_up_in_a_straight_line():
    assert lr_at(1) < lr_at(2) < lr_at(30)
    assert math.isclose(lr_at(10) / lr_at(5), 2, rel_tol=0.01)

def test_it_ends_at_a_tenth_of_the_peak():
    assert math.isclose(lr_at(600), 0.0003, rel_tol=1e-9)

def test_the_highest_rate_is_where_the_warm_up_ends():
    assert max(range(1, 601), key=lr_at) == 30

def test_it_is_the_books_schedule_at_every_step():
    for step in range(0, 601):
        warm = min(1.0, step / 30)
        book = 0.003 * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / 600)))
        assert math.isclose(lr_at(step), book, rel_tol=1e-12, abs_tol=1e-15)
```

```python solution=schedule
import math

def lr_at(step, peak=0.003, steps=600, warmup=30):
    """A linear warm-up to `peak` over `warmup` steps, times a cosine that falls
    from 1 at step 0 to 0.1 at `steps`."""
    warm = min(1.0, step / warmup)
    cosine = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
    return peak * warm * cosine

if __name__ == "__main__":
    for step in (1, 30, 300, 600):
        print(f"step {step:3d}  learning rate {lr_at(step):.4f}")
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-20).

- **P1.** A schedule warms up in a straight line from 0 to 0.003 in 100 steps, then
  follows half a cosine down to 0.0003 at step 1,100. What is the learning rate at
  steps 50, 100 and 600?
- **P2.** What does a model that knows nothing lose per character with 164
  characters? A new model starts far above that. What would you suspect?
- **I1.** Write the schedule as a function. Check your answers, and find the rate
  at step 350. Is it closer to the top or to the bottom?

## Exercises

1. Add a learned gain to RMSNorm (Qwen has one): a [d] parameter multiplied
   into every row. You need a broadcast op (row vector to matrix) and its VJP
   (column sums).
2. Replace RoPE with learned position embeddings (a [T, d] parameter added
   to the embeddings). Compare validation loss.
3. Increase d to 128 and blocks to 4. What happens to tokens/s, and why
   (chapter 16's last point)?
4. Add dropout: during training, set a random fraction of the activations to 0
   and scale up the rest. What is its VJP? Watch the train/validation gap.
5. Make the validation text fair: in `main`, hold out every tenth block of
   1,000 characters instead of the last 10%. Do you get my 2.43? How much of
   the gap between the two losses is left, and what is that part?

## Further reading

- Olsson et al., "In-context learning and induction heads", 2022. The copying model of this chapter, found inside real language models: heads that look for an earlier occurrence of the current token and predict what came after it. <https://arxiv.org/abs/2209.11895>
- Karpathy, nanoGPT: a small, complete GPT training codebase, to compare with `transformer.py`. <https://github.com/karpathy/nanoGPT>
- Vaswani et al., "Attention is all you need", NeurIPS 2017. Read it now, after building one. <https://arxiv.org/abs/1706.03762>
