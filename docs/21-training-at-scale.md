# 21. Training at scale

The tiny model of chapter 20 trains with a loop not much fancier than the
perceptron's. Real training runs pile techniques on top of that loop, each one
the answer to a particular way in which training goes wrong. The most important
of them, the Adam optimizer, is worth building yourself, so it comes first.

## One step size doesn't fit all

Gradient descent multiplies every gradient by the same learning rate, and that
is a problem whenever the slopes differ wildly. If one parameter's slope is a
million times another's, no rate suits both: the steep one diverges long before
the flat one has moved (chapter 2).

**Adam** gives each parameter its own scale. It keeps two **running averages**,
of the gradient (m) and of the squared gradient (v), and each step mixes the
newest gradient g into them: m ← β₁·m + (1 − β₁)·g, and v ← β₂·v + (1 − β₂)·g²,
with β₁ = 0.9 and β₂ = 0.99 in the code below. Then it moves each parameter by

    lr · m / (√v + ε)

Dividing by √v cancels the gradient's size, so a parameter on a steep slope and
one on a flat slope both move about lr per step. Averaging m also smooths out
the noise between batches. (ε is a tiny number that keeps the division safe
when v is 0.)

Both averages start at 0, so for the first few steps they are too small: after
t steps of a steady gradient g, m is only (1 − β₁^t)·g, which after the first
step is a tenth of g. Dividing m by 1 − β₁^t, and v by 1 − β₂^t, corrects that;
the lines with `m_hat` and `v_hat` below do exactly this.

## Build it: Adam

Save as `python/mine/adam.py`. It reuses the copying model of chapter 20:

```python
import numpy as np
from copycat import train

def gradient_descent(lr):
    def update(w, g, step):
        for name in w:
            w[name] = w[name] - lr * g[name]
    return update

def adam(lr, b1=0.9, b2=0.99, eps=1e-8):
    m, v = {}, {}
    def update(w, g, step):
        for name in w:
            m[name] = b1 * m.get(name, 0.0) + (1 - b1) * g[name]
            v[name] = b2 * v.get(name, 0.0) + (1 - b2) * g[name] ** 2
            m_hat = m[name] / (1 - b1 ** step)   # the averages start at 0: correct for it
            v_hat = v[name] / (1 - b2 ** step)
            w[name] = w[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return update

if __name__ == "__main__":
    # Two parameters whose slopes differ a million times; the best value of both is 1.
    for name, update in (("gradient descent", gradient_descent(0.001)), ("Adam", adam(0.01))):
        w = {"steep": np.array(0.0), "flat": np.array(0.0)}
        for step in range(1, 1001):
            g = {"steep": 1000 * (w["steep"] - 1), "flat": 0.001 * (w["flat"] - 1)}
            update(w, g, step)
        print(f"{name:16}  steep {w['steep']:.3f}   flat {w['flat']:.3f}")

    print("the copying model, 300 steps: median loss on the repeated half, 5 seeds")
    for name, make, rates in (("gradient descent", gradient_descent, (0.1, 0.3, 1.0, 3.0)),
                              ("Adam", adam, (0.001, 0.003, 0.01, 0.03))):
        for lr in rates:
            runs = [train(True, make(lr), steps=300, seed=s)[1] for s in range(5)]
            print(f"{name:16}  lr {lr:<6} {np.median(runs):6.3f}   ({min(runs):.3f} to {max(runs):.3f})")
```

```
$ uv run mine/adam.py
gradient descent  steep 1.000   flat 0.001
Adam              steep 1.000   flat 1.000
the copying model, 300 steps: median loss on the repeated half, 5 seeds
gradient descent  lr 0.1     0.970   (0.564 to 1.750)
gradient descent  lr 0.3     0.346   (0.276 to 1.069)
gradient descent  lr 1.0     0.801   (0.633 to 1.552)
gradient descent  lr 3.0     4.618   (4.384 to 6.545)
Adam              lr 0.001   1.524   (0.861 to 1.814)
Adam              lr 0.003   0.541   (0.366 to 1.290)
Adam              lr 0.01    0.438   (0.386 to 1.109)
Adam              lr 0.03    1.216   (0.403 to 2.027)
```

The first two lines are what Adam is for. After 1,000 steps, gradient descent
had solved the steep parameter and moved the flat one 0.1% of the way; Adam had
solved both.

The copying model is less flattering to Adam. On it Adam isn't better, because
gradient descent with a good learning rate does as well: a median of 0.346 at
lr 0.3, against Adam's 0.438 at lr 0.01. The model has one layer, carefully
scaled starting weights and an RMSNorm that evens out sizes, so its slopes are
similar already and Adam has little to correct. Adam earns its place in deep
models, where the slopes aren't similar and nobody can afford to search for a
good rate. Look at the ranges in brackets, too, before you conclude anything
from one run: those two best settings overlap (0.276 to 1.069 against 0.386 to
1.109), and Adam at lr 0.03 finished anywhere between 0.403 and 2.027,
depending only on the seed.

## The rest of the list

Adam is one item on a longer list, and everything on it shows up in
`python/llm/distill.py` (chapter 26):

- **AdamW** is Adam plus weight decay, a pull toward zero applied to the weight
  matrices only. The next section explains the decay and the W.
- A **learning-rate schedule** changes the step size during the run: warm up
  linearly for the first few percent of steps, then decay along a cosine, as
  chapter 20 did. The reasons and the formula come two sections below.
- The gradient of a batch is the average over its examples, so a batch that
  doesn't fit in memory can run in pieces whose gradients are added, as
  chapter 20's 8 windows did. This is **gradient accumulation**. Weight every
  token equally in the step, not per piece.
- One bad batch can produce a huge gradient. Gradient clipping (chapter 20)
  scales the gradient down to length 1 whenever its overall length exceeds 1,
  so that the bad batch can't wreck the model.
- float32 matrix products move 4 bytes per number. **Mixed precision** runs
  them in **bf16** (16-bit floats with float32's exponent range) instead, which
  halves the memory traffic and is much faster on matrix hardware. The weights
  and optimizer state stay in float32.
- For long sequences, memory is dominated by the activations, the forward
  pass's intermediate values, which the backward pass needs. **Activation
  checkpointing** keeps only each block's input and recomputes the rest during
  the backward pass. That costs about 30% more compute and needs only a
  fraction of the memory.
- The logits for 8k positions over a 248k vocabulary would take 8 GB in
  float32. A **chunked loss** computes the output layer and the loss a chunk of
  positions at a time, and recomputes each chunk in the backward pass. The idea
  is the one behind chapter 15's fusion: an intermediate result that is cheap
  to recompute isn't worth storing.
- Training loss alone can't tell learning from memorizing, so evaluate on
  held-out data the model never trained on (the last section).

<!-- figure: schedule | The learning-rate schedule of the distillation run (distill.py's lr_at): a linear warmup over the first 5% of steps, then a cosine down to 10% of the peak learning rate of 3·10⁻⁵. -->

## Weight decay and the W in AdamW

Large weights make a model touchy: a small change of the input becomes a large
change of the output. Weight decay shrinks every weight a little on each step,
so that only the weights the data keeps asking for stay large.

There are two ways to write it, with a small constant λ. One adds λ·w to the
gradient, which is the gradient of a penalty ½λ·Σw² in the loss. The other
shrinks the weight directly:

    w ← w − lr · (step from the gradient) − lr · λ · w

For plain gradient descent they are the same thing: expand w − lr·(g + λ·w)
and you get the line above. For Adam they aren't. A term inside the gradient
gets divided by √v like everything else, so the decay a weight receives is
roughly lr·λ·w/√v instead of lr·λ·w. Weights with large gradients would hardly
decay, and weights with small ones would decay a lot. Nobody asked for that.
AdamW takes the decay out of the division (**decoupled** decay), and every
weight shrinks at the same rate.

Biases and the scales of the norms are usually left out. There are few of them,
and pulling a scale toward 0 switches its layer off.

To watch both kinds of decay on a weight with large gradients and one with small ones, save it as `python/mine/decay.py`:

```python
import numpy as np
from adam import adam

lam, lr = 0.1, 0.01
print("size of the final weights, both started at 1; decay 0.1; the data pulls neither one anywhere")
for name in ("Adam, decay added to the gradient", "AdamW, decay outside the division"):
    w, update = {"large gradients": np.array(1.0), "small gradients": np.array(1.0)}, adam(lr)
    for step in range(1, 1001):
        sign = (-1) ** step                      # the data's gradient flips sign: no net pull on w
        g = {"large gradients": sign * 1000.0, "small gradients": sign * 0.001}
        if name.startswith("Adam,"):
            g = {k: g[k] + lam * w[k] for k in w}
        update(w, g, step)
        if name.startswith("AdamW"):
            w = {k: v * (1 - lr * lam) for k, v in w.items()}
    print(f"{name:35}", {k: round(abs(float(v)), 3) for k, v in w.items()})
```

```
$ uv run mine/decay.py
size of the final weights, both started at 1; decay 0.1; the data pulls neither one anywhere
Adam, decay added to the gradient   {'large gradients': 1.017, 'small gradients': 0.0}
AdamW, decay outside the division   {'large gradients': 0.374, 'small gradients': 0.374}
```

The data's gradient flips sign at every step, so it pulls neither weight anywhere and only sets the size of v. With the decay inside the gradient, Adam divides it by √v: the weight with gradients of 1,000 hardly feels it and stays near 1, while the one with gradients of 0.001 is pulled to 0. AdamW shrinks both by the same factor per step, which would be (1 − lr·λ)¹⁰⁰⁰ = 0.368 for a weight left alone; the 0.374 is that plus the wobble the sign flips leave.

## The schedule as a formula

The gradient of a batch is noisy, so with a fixed step size the weights never
settle on a good point: they end up *jittering* around it, at a distance that
grows with the step. Large steps get near quickly, and small ones settle, so a
schedule takes both, large steps first and small ones last. The warmup at the
start answers a different problem: Adam's averages are noisy for the first few
steps. After the warmup, with s going from 0 to 1 over the rest of the run:

    lr(s) = low + ½ · (peak − low) · (1 + cos(π·s))

At s = 0 the cosine is 1 and this is the peak. At s = 1 it is −1 and this is
`low`. In between, the rate leaves the peak slowly, falls fastest in the middle
and flattens out again as it reaches `low`. The figure above is this curve for
the distillation run of chapter 26, with `low` set to 10% of the peak.

To watch noisy gradients jitter around a minimum, with a fixed learning rate and with this section's cosine, save it as `python/mine/jitter.py`:

```python
import numpy as np

def lr_at(s, peak=0.1, low=0.01):
    return low + 0.5 * (peak - low) * (1 + np.cos(np.pi * s))

def distance(schedule, steps=1000, runs=2000):
    """Root mean square distance from the minimum of w² after each step, with noisy gradients."""
    rng = np.random.default_rng(0)
    w, out = np.full(runs, 3.0), []
    for step in range(steps):
        w = w - schedule(step / steps) * (2 * w + rng.standard_normal(runs))
        out.append(np.sqrt(np.mean(w ** 2)))
    return np.array(out)

if __name__ == "__main__":
    fixed, cosine = distance(lambda s: 0.1), distance(lr_at)
    print("step    fixed lr 0.1    cosine from 0.1 to 0.01")
    for step in (10, 100, 500, 1000):
        print(f"{step:4}{fixed[step - 1]:15.3f}{cosine[step - 1]:15.3f}")
```

```
$ uv run mine/jitter.py
step    fixed lr 0.1    cosine from 0.1 to 0.01
  10          0.359          0.359
 100          0.161          0.159
 500          0.167          0.122
1000          0.165          0.051
```

The loss is w² and every gradient carries noise of size 1. Each line is the typical distance from the minimum over 2,000 runs, from a start at 3. The two arrive together (0.359 after 10 steps). Then the fixed rate stops improving at about 0.165, where the noise of a step is as large as what the step gains, while the cosine keeps going down with its rate, to 0.051.

<!-- figure: c21-jitter | Distance from the minimum of w² with noisy gradients, over 2,000 runs. A fixed learning rate levels off; the cosine, which lowers the rate, keeps closing in. -->

## Sixteen bits, two ways

The 16-bit floats of mixed precision have to share their bits between the
number's *range* (the exponent) and its *precision* (the fraction), and 16 bits
don't go far. The two common formats share them differently: fp16 gives 5 to
the range and 10 to the precision, bf16 gives 8 and 7, and both keep one bit
for the sign. Save as `python/mine/smallfloats.py`:

```python
import numpy as np

def bf16(x):
    """Round a float32 to bf16: keep its top 16 bits (sign, 8 exponent bits, 7 of the 23 fraction bits)."""
    bits = np.float32(x).view(np.uint32)
    half_up = bits + 0x7FFF + ((bits >> 16) & 1)               # round to nearest, ties to even
    return (half_up & 0xFFFF0000).astype(np.uint32).view(np.float32)

print("value          fp16          bf16")
for v in (1.001, 3.14159265, 70000.0, 1e-9):
    with np.errstate(over="ignore"):
        print(f"{v:<12g} {float(np.float16(v)):<13g} {float(bf16(v)):g}")

w = {"float32": np.float32(1), "bf16": np.float32(1)}
for _ in range(1000):                            # a thousand small updates to a weight
    w["float32"] = w["float32"] - np.float32(3e-5)
    w["bf16"] = bf16(w["bf16"] - np.float32(3e-5))
print("1 - 1000 · 0.00003 =", {k: round(float(v), 4) for k, v in w.items()})

g = np.float32(3e-8)                             # a small gradient, and a scale of 2^15
print("fp16 gradient:", float(np.float16(g)), " scaled, then unscaled:", float(np.float16(g * 2**15)) / 2**15)
```

```
$ uv run mine/smallfloats.py
value          fp16          bf16
1.001        1.00098       1
3.14159      3.14062       3.14062
70000        inf           70144
1e-09        0             9.96806e-10
1 - 1000 · 0.00003 = {'float32': 0.97, 'bf16': 1.0}
fp16 gradient: 5.960464477539063e-08  scaled, then unscaled: 3.000604920089245e-08
```

fp16 is the more precise one: it keeps 1.001 as 1.00098, where bf16 can't tell
1.001 from 1. But fp16 ends at 65,504, so 70,000 is already infinity, while
bf16 reaches as far as float32 and stores it as 70,144.

Training with bf16 needs the weights kept in float32. Below 1, neighbouring
bf16 numbers are 0.004 apart, so an update of 0.00003 rounds away, a thousand
times in a row, and the weight never moves: after the loop the float32 weight
is at 0.97 and the bf16 one is still at 1.0. The products therefore run in
bf16, and the updates are added to a float32 copy.

fp16 needs **loss scaling**, because small gradients fall off its lower end:
here 3·10⁻⁸ came out twice as large, and anything below that becomes 0.
Multiply the loss by 2¹⁵ and, by the chain rule, every gradient grows by the
same factor, into the range that fp16 can hold; then divide it out again in
float32, which brings the 3·10⁻⁸ back almost exactly. bf16 has the range
already and doesn't need this, which is why it won for training.

## More than one GPU

Count what training needs per parameter in float32: 4 bytes for the weight, 4
for its gradient and 8 for Adam's two averages. That is 16 bytes, so a model of
8 billion parameters takes 128 GB before the first activation, and something
has to be cut up:

| what is split | each GPU holds | what travels |
|---|---|---|
| **data**: the examples | the whole model, some of the batch | the gradients, once per step |
| **tensor**: each matrix | a slice of every layer | activations, inside every layer |
| **pipeline**: the layers | a few whole layers | activations, between groups of layers |

Data parallelism is the simplest, and it is *exact*: the gradient of a batch is
an average over examples, so machines can average their parts. The average
needs everyone's numbers, though, and if they all go to one machine, that
machine's connection becomes the bottleneck. A **ring** avoids it. Every
machine passes one piece of the gradient to its neighbour on the right, which
adds its own share and passes the sum on; once each piece has collected every
share, the finished pieces go round the ring once more, as copies. Save as
`python/mine/parallel.py`:

```python
import numpy as np
from copycat import batch, build
from leangrad import cpu, grad

t, _, loss, P = build(True)
grads = grad(t, loss, list(P.values()))
rng = np.random.default_rng(0)
w = {k: rng.standard_normal(t.shape(v)) / np.sqrt(t.shape(v)[0]) for k, v in P.items()}
examples = [batch(rng) for _ in range(8)]

def gradient(part):
    """The average gradient of some examples, as one long vector."""
    runs = [cpu.run(t, {**w, **e}) for e in part]
    return np.mean([np.concatenate([out[g].ravel() for g in grads]) for out in runs], axis=0)

alone = gradient(examples)
workers = [gradient(examples[i::4]) for i in range(4)]         # 4 machines, 2 examples each
n, chunks = len(alone), 4
parts = [np.array_split(g, chunks) for g in workers]           # parts[worker][chunk]
sent = 0
for phase in ("add", "copy"):                    # a ring: everyone sends one chunk to the right
    for r in range(chunks - 1):
        first = 0 if phase == "add" else 1
        moving = [(i, (i - r + first) % chunks) for i in range(chunks)]
        data = [parts[i][c].copy() for i, c in moving]
        for (i, c), d in zip(moving, data):
            right = (i + 1) % chunks
            parts[right][c] = parts[right][c] + d if phase == "add" else d
            sent += len(d)
result = [np.concatenate(p) / 4 for p in parts]
print(f"{n} numbers per gradient; each worker sent {sent / chunks:.0f}")
print(f"largest difference from one machine: {max(abs(r - alone).max() for r in result):.1e}")
```

```
$ uv run mine/parallel.py
3584 numbers per gradient; each worker sent 5376
largest difference from one machine: 5.6e-17
```

Four machines with two examples each found the gradient of one machine with
eight, to float64's last digits (the largest difference is 5.6·10⁻¹⁷). With P
machines, each sends 2·(P − 1)/P times the gradient's length: P − 1 rounds of
adding and P − 1 rounds of copying, each moving a P-th of the gradient. For
P = 4 that is 1.5 times (the output's 5,376 numbers for a gradient of 3,584),
and it is never more than twice, however many machines there are. All connections
are busy all the time, and none carries more than the others.

Data parallelism splits the work but not the memory: every machine still holds
everything. **ZeRO** repairs that by giving each machine only its share of the
optimizer's averages (and, if needed, of the gradients and weights); the
machine fetches the rest when it is needed. Tensor parallelism splits the
matrices themselves and has to talk in every layer, so it stays among the GPUs
of one machine, which have fast links between them. A pipeline talks little,
but each stage has to wait for the one before it, so with a single batch under
way only one stage works at a time; several small batches under way at once
keep the others busy. The largest runs use all three together.

## Scaling laws

You have a fixed budget of arithmetic, and two ways to spend it. A model with N
parameters trained on D tokens costs about 6·N·D operations: 2 per weight and
token forward, and 4 backward, because each matrix product needs two more in
the backward pass, one for each of its factors (chapter 5). Should you spend it
on N or on D?

The held-out loss falls smoothly with both, as a *power law*: each tenfold
increase takes away about the same fraction of what can still be gained. These
curves are called **scaling laws**, and they make the loss of a large model
predictable before anyone pays for it: train small models of several sizes,
draw the line, and read off the large one. Kaplan and others showed this in
2020. Hoffmann and others repeated it more carefully in 2022, and found that N
and D should grow *together*, at about 20 tokens per parameter. Their model
Chinchilla (70 billion parameters, 1.4 trillion tokens) beat models several
times its size that had seen less text.

That is the best model for a given *training* budget. If many people will use
the model, the cost of running it counts too, and then a smaller one, trained
far longer than this rule says, is the better buy; that is what most open
models are today.

By this measure our tiny transformer, with 102,912 parameters, would like 2
million characters. Chapter 20 gave it about 320,000 (90% of the corpus),
roughly a sixth of that.

## Measure on text the model hasn't seen

Chapter 1 gave the test for whether a model has learned anything or only
memorized its text: keep some data aside, never train on it, and trust only the
loss there. Language models make the danger easy to see. The bigram model of
chapter 17 reached 0.94 nats on the text it was counted from, and a table with
a row for every earlier *sentence* would reach nearly 0 there and be useless
anywhere else. While both losses fall, the model is learning. When the training
loss falls and the held-out one doesn't, it is memorizing (overfitting,
chapter 1), and the cures are more data, a smaller model, or stopping. Chapter
20's table shows the beginning of it.

To watch the two losses part, fit models that remember more and more of the text before each character on the first 80% of the Zen of Python (`import this`), and score them on the last 20%, save it as `python/mine/heldout.py`:

```python
import codecs
import contextlib
import io
from collections import Counter
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import this
text = codecs.decode(this.s, "rot13")            # the Zen of Python: about 850 characters
cut = int(len(text) * 0.8)
train, test = text[:cut], text[cut:]
alphabet = sorted(set(text))

def fit(order):
    """Counts of what follows each context of `order` characters in the training text."""
    seen = {}
    for i in range(order, len(train)):
        seen.setdefault(train[i - order:i], Counter())[train[i]] += 1
    return seen

def loss(seen, order, part, alpha=0.1):
    """Mean surprise of `part`, in nats; every character gets a head start of alpha."""
    total = 0
    for i in range(order, len(part)):
        counts = seen.get(part[i - order:i], Counter())
        p = (counts[part[i]] + alpha) / (sum(counts.values()) + alpha * len(alphabet))
        total -= np.log(p)
    return total / (len(part) - order)

def losses(order):
    seen = fit(order)
    return loss(seen, order, train), loss(seen, order, test)

if __name__ == "__main__":
    print("context   training text   held-out text")
    for order in range(4):
        print(f"{order:7}{losses(order)[0]:14.2f}{losses(order)[1]:16.2f}")
```

```
$ uv run mine/heldout.py
context   training text   held-out text
      0          3.12            3.11
      1          2.05            2.95
      2          1.47            3.00
      3          1.37            3.26
```

A model with no context is a letter frequency, and it does as well on text it hasn't seen as on text it has (3.12 and 3.11). With each character of context the training loss falls (2.05, 1.47, 1.37), but the held-out loss stops falling after the first (2.95, 3.00) and then rises to 3.26: the longer contexts have memorized the training text. Every character gets a head start of 0.1, so that one the table never saw doesn't cost infinity (chapter 17). The text is short, so the numbers are crude; the pattern is what to look for in a real run.

<!-- figure: c21-heldout | Loss on the text a model was fitted to and on text it never saw, as the model remembers more context. The two part after one character. -->

If you use the held-out text to choose settings, keep a third set as well, as
chapter 1 does: its validation set is for choosing, and its test set for one
measurement at the very end. After a hundred experiments judged on the same
held-out text, you have fitted your *choices* to it, and it has become training
data without a single training step on it.

## Fill in the code

Adam's update, as `mine/adam.py` writes it: two moving averages, corrected
because they start at 0, and a step of about `lr` whatever the gradient's
scale. The checks run the chapter's two parameters, whose slopes differ a
million times.

```python exercise=adam file=mine/ex_adam.py
import numpy as np

def adam(lr, b1=0.9, b2=0.99, eps=1e-8):
    """An update for a dict of parameters, called with step = 1, 2, 3, ..."""
    m, v = {}, {}
    def update(w, g, step):
        for name in w:
            m[name] = ___                     # a moving average of the gradient
            v[name] = ___                     # ... and of its square
            m_hat = ___                       # both start at 0: correct for it
            v_hat = ___
            w[name] = w[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return update

if __name__ == "__main__":
    w, update = {"steep": np.array(0.0), "flat": np.array(0.0)}, adam(0.01)
    for step in range(1, 1001):
        update(w, {"steep": 1000 * (w["steep"] - 1), "flat": 0.001 * (w["flat"] - 1)}, step)
    print(w)
```

```python check=adam
import numpy as np
from ex_adam import adam

def test_the_first_step_is_lr_whatever_the_scale():
    w, update = {"a": np.array(0.0), "b": np.array(0.0)}, adam(0.01)
    update(w, {"a": np.array(1000.0), "b": np.array(-0.001)}, 1)
    assert np.isclose(w["a"], -0.01, rtol=1e-4) and np.isclose(w["b"], 0.01, rtol=1e-4)

def test_both_slopes_reach_their_best_value():
    w, update = {"steep": np.array(0.0), "flat": np.array(0.0)}, adam(0.01)
    for step in range(1, 1001):
        update(w, {"steep": 1000 * (w["steep"] - 1), "flat": 0.001 * (w["flat"] - 1)}, step)
    assert abs(w["steep"] - 1) < 0.01 and abs(w["flat"] - 1) < 0.05

def test_it_is_adam_step_for_step():
    rng = np.random.default_rng(3)
    w, update = {"x": np.zeros(4)}, adam(0.003)
    m = v = np.zeros(4)
    x = np.zeros(4)
    for step in range(1, 30):
        g = rng.normal(size=4)
        update(w, {"x": g}, step)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
        x = x - 0.003 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.99 ** step)) + 1e-8)
        assert np.allclose(w["x"], x)
```

```python solution=adam
import numpy as np

def adam(lr, b1=0.9, b2=0.99, eps=1e-8):
    """An update for a dict of parameters, called with step = 1, 2, 3, ..."""
    m, v = {}, {}
    def update(w, g, step):
        for name in w:
            m[name] = b1 * m.get(name, 0.0) + (1 - b1) * g[name]        # a moving average of the gradient
            v[name] = b2 * v.get(name, 0.0) + (1 - b2) * g[name] ** 2   # ... and of its square
            m_hat = m[name] / (1 - b1 ** step)                          # both start at 0: correct for it
            v_hat = v[name] / (1 - b2 ** step)
            w[name] = w[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return update

if __name__ == "__main__":
    w, update = {"steep": np.array(0.0), "flat": np.array(0.0)}, adam(0.01)
    for step in range(1, 1001):
        update(w, {"steep": 1000 * (w["steep"] - 1), "flat": 0.001 * (w["flat"] - 1)}, step)
    print(w)
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-21).

- **P1.** Adam's first step, with both bias corrections: how far does a weight move
  if its gradient is 0.001? And if it is 1,000?
- **P2.** A gradient is (3, 4), and clipping allows a length of 1. What is left? What
  did clipping keep?
- **P3.** Eight GPUs train a model of 1 billion parameters with a ring, in float32.
  How much does each one send per step? How long does that take at 10 GB/s, and
  what would 16 GPUs change?
- **I1.** Write Adam for one weight in a few lines and feed it the gradient 5 three
  times, with lr = 0.1. Then feed it 5, −5, 5. What does the change of sign do?

## Exercises

1. In `adam.py`, set `b1 = 0`, then `b2 = 0`. What is left of Adam in each case?
2. Remove the two bias corrections (`m_hat = m`, `v_hat = v`). How large is the
   first step now, compared with lr?
3. Accumulate gradients over two batches of different sizes, first weighting
   every *token* equally, then every *batch*. Show with numbers that the
   results differ.
4. Add a warmup and a cosine to the copying model. Does the spread between seeds
   shrink?

## Further reading

- Kingma and Ba, "Adam: a method for stochastic optimization", ICLR 2015. <https://arxiv.org/abs/1412.6980>
- Loshchilov and Hutter, "Decoupled weight decay regularization", ICLR 2019. AdamW. <https://arxiv.org/abs/1711.05101>
- Loshchilov and Hutter, "SGDR: stochastic gradient descent with warm restarts", ICLR 2017. Cosine schedules. <https://arxiv.org/abs/1608.03983>
- Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour", 2017. Learning-rate warmup. <https://arxiv.org/abs/1706.02677>
- Liu et al., "On the variance of the adaptive learning rate and beyond", ICLR 2020. Why Adam needs warmup. <https://arxiv.org/abs/1908.03265>
- Pascanu, Mikolov and Bengio, "On the difficulty of training recurrent neural networks", ICML 2013. Gradient clipping. <https://arxiv.org/abs/1211.5063>
- Micikevicius et al., "Mixed precision training", ICLR 2018. <https://arxiv.org/abs/1710.03740>
- Kalamkar et al., "A study of BFLOAT16 for deep learning training", 2019. <https://arxiv.org/abs/1905.12322>
- Chen, Xu, Zhang and Guestrin, "Training deep nets with sublinear memory cost", 2016. Activation checkpointing. <https://arxiv.org/abs/1604.06174>
- Hsu et al., "Liger Kernel: efficient Triton kernels for LLM training", 2024. The fused linear cross-entropy. <https://arxiv.org/abs/2410.10989>
- Kaplan et al., "Scaling laws for neural language models", 2020. <https://arxiv.org/abs/2001.08361>
- Hoffmann et al., "Training compute-optimal large language models", 2022. Chinchilla. <https://arxiv.org/abs/2203.15556>
- Rajbhandari et al., "ZeRO: memory optimizations toward training trillion parameter models", SC 2020. <https://arxiv.org/abs/1910.02054>
- Shoeybi et al., "Megatron-LM: training multi-billion parameter language models using model parallelism", 2019. Tensor parallelism. <https://arxiv.org/abs/1909.08053>
- Huang et al., "GPipe: efficient training of giant neural networks using pipeline parallelism", NeurIPS 2019. <https://arxiv.org/abs/1811.06965>
