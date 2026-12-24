# 30. Smaller changes, smaller numbers: LoRA and quantization

**Read:** `python/llm/lora.py` and `python/llm/quantize.py`.
**Run** (inside nix-shell, from `python/`):

    uv run --group llm llm/system_one.py --lora 16 --lr 2e-4 --out system_one_lora
                                               # chapter 29 again, with LoRA    (~25 min)
    uv run --group llm llm/quantize.py         # chapter 29's model in 8 to 2 bits

Chapter 29's model has 494 million weights, and to fine-tune it I kept four
numbers for each one: the weight, its gradient and Adam's two averages. In
32-bit floats that is 16 bytes per weight, or 7.9 GB before the first activation
has been computed. A 7-billion-weight model would need 112 GB, which is more
than most of us have lying around.

Two independent ideas make this smaller. **LoRA** trains few numbers, a small
correction beside frozen weights; **quantization** makes each number small, 4
bits instead of 16. Both rest on the same observation, that a trained network
holds far more precision than it needs. We'll measure how far that holds, and
where it breaks.

## LoRA: a smaller change

### What a fine-tune changes

Fine-tuning turns a weight matrix W into W + D. D has as many entries as W, but it
may carry much less information. Chapter 3 explained **rank**: a matrix of rank r
is a sum of r outer products, so it can be written as B·A with B of shape `[out,
r]` and A of shape `[r, in]`. LoRA ("low-rank adaptation", Hu et al., 2021) bets
that a good D of low rank exists, and trains B and A *instead of* D:

    y = x·Wᵀ + (α/r) · (x·Aᵀ)·Bᵀ        W frozen, A and B trained

<!-- figure: lora | One layer with LoRA. The input goes through the frozen matrix W and, beside it, through two thin matrices. Only the thin ones are trained. -->

For one of our 896 × 896 matrices and r = 16, that is 896 · 16 · 2 = 28,672
trained numbers beside 802,816 frozen ones. In the whole model: 8.8 million, 1.8%
of 494 million.

It is less of a gamble than it sounds. Aghajanyan et al. fine-tuned language
models while letting them move only inside a small random subspace of the
weights, and on one task (deciding whether two sentences mean the same), 200
trained numbers gave a RoBERTa model 90% of the performance of full fine-tuning.
Two hundred. The pretrained model already has the features; a new task mostly
has to reweight them.

### The details that make it work

**Brackets.** (x·Aᵀ)·Bᵀ costs r·(in + out) multiplications. x·(B·A)ᵀ would build
the big matrix first and cost in·out more. It is chapter 3's point about grouping,
and here it is what makes the method cheap.

**B starts at zero.** Then B·A = 0 and training starts from exactly the original
model. A starts random. They can't both start at zero: the gradient of B
contains A and the gradient of A contains B, so with both at zero neither would
ever move. Write G = ∂L/∂W, the gradient that W would have received. Then

    ∂L/∂B = (α/r) · G·Aᵀ          ∂L/∂A = (α/r) · Bᵀ·G

In the first step only B moves; A follows once B isn't zero. This is chapter 5 at
work: two matmuls and their VJPs.

**The scale α/r** lets you change r without tuning the learning rate again. I use
α = 2r, so the scale is 2.

**Merging.** After training, compute W + (α/r)·B·A once and store it as W. The
model has its old shape and speed, and nobody can tell that LoRA was ever
involved. Or don't merge, and keep one base model with many small corrections,
one for each customer or task, like lenses that clip onto the same camera. Ours
takes 35 MB in 32 bits, against 988 MB for the model in 16.

### Build it: a correction of rank r

Let's watch it work on one layer. W is "pretrained", and the new task wants
W + D, where D has four strong directions and a little noise in all the others.
We train A and B by gradient descent, with the gradients above written by hand.
Save as
`python/mine/lowrank.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
d, n = 64, 2000

# A "pretrained" layer, and a new task whose best weights differ from it by a
# few strong directions plus a little of everything.
W = rng.normal(size=(d, d)) / np.sqrt(d)
D = rng.normal(size=(d, 4)) @ rng.normal(size=(4, d)) / d + 0.02 * rng.normal(size=(d, d))
X = rng.normal(size=(n, d))
Y = X @ (W + D).T

share = np.linalg.svd(D, compute_uv=False)**2
print("share of the change in its top 1, 2, 4, 8 directions:",
      " ".join(f"{share[:r].sum() / share.sum():.2f}" for r in (1, 2, 4, 8)))

def loss(M):
    return ((X @ M.T - Y)**2).mean()

print(f"before training: loss {loss(W):.4f}")
for r in (1, 2, 4, 8):
    A = rng.normal(size=(r, d)) / np.sqrt(d)
    B = np.zeros((d, r))
    for step in range(3000):
        E = X @ (W + B @ A).T - Y  # W never changes
        G = 2 * E.T @ X / n        # what the gradient of W would be
        B, A = B - 0.1 * G @ A.T, A - 0.1 * B.T @ G
    print(f"rank {r}: {A.size + B.size:4} numbers trained instead of {W.size}, loss {loss(W + B @ A):.4f}")

merged = W + B @ A
x = X[:1]
print("merged layer gives the same output:", np.allclose(x @ merged.T, x @ W.T + (x @ A.T) @ B.T))
```

```
$ uv run mine/lowrank.py
share of the change in its top 1, 2, 4, 8 directions: 0.31 0.51 0.75 0.81
before training: loss 0.0942
rank 1:  128 numbers trained instead of 4096, loss 0.0654
rank 2:  256 numbers trained instead of 4096, loss 0.0459
rank 4:  512 numbers trained instead of 4096, loss 0.0229
rank 8: 1024 numbers trained instead of 4096, loss 0.0176
merged layer gives the same output: True
```

Four directions hold 75% of the change, and rank 4 removes 76% of the loss (0.0942
to 0.0229) with an eighth of the numbers. Rank 8 adds little, because what
remains is spread thinly over 60 directions, a little in each. The rank of the
*task* decides which r is enough, and the task doesn't tell you in advance.

### In the code

`LoRA` is a module around a linear layer:

```python
def forward(self, x):
    return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)
```

`add` freezes the model and wraps the four projections of attention and the three
of the feed-forward layer, in every block. Norms and the embedding table stay as
they are. The training loop doesn't change, except that it gives the optimizer
only the parameters that still ask for a gradient. `merge` puts everything back.

The learning rate is 2·10⁻⁴, twenty times that of the full fine-tune. The
correction starts at zero and has a long way to go, and it can't wreck W.

### Results: the same on the trained tasks, better on the new one

I repeated chapter 29's training with LoRA at rank 16: same data, same 750 steps.
And I ran both methods with a second seed, which changes the training data, their
order and the test questions. Each seed has three rows: the model before
training, then after each method.

| | yes/no | choice | score | **unseen** |
|---|---:|---:|---:|---:|
| seed 0, before | 65.9% | 65.2% | 18.9% | 46.8% |
| full fine-tune | 79.1% | 98.9% | 65.9% | 65.4% |
| LoRA | 78.6% | 98.9% | 66.3% | **79.6%** |
| seed 1, before | 65.2% | 63.4% | 19.7% | 48.3% |
| full fine-tune | 79.0% | 99.1% | 69.7% | 56.6% |
| LoRA | 79.3% | 98.7% | 68.9% | **80.2%** |

On the three trained tasks the two methods are equal, in the sense that every
difference is within the noise of 1,000 questions (about ±1.3 points; ±3 for
the 264 of the score). On the unseen task LoRA is 14 and 24 points better, and
better calibrated there too: an ECE of 0.046 and 0.051 against 0.100 and 0.125.

I expected LoRA to be a cheap imitation of the real thing, and here it is the
better method. There is a plausible reason, and it is in the title of a paper:
Biderman et al. compared the two on code and maths and called their paper "LoRA
learns less and forgets less". The full fine-tune is free to change anything,
including what the model needed for bank questions; a correction of rank 16 has
less room to do damage. The paper also found that full fine-tuning learned
*more* of the new material, by a clear margin, and our tasks are easy, so we see
only LoRA's good side. Two seeds and one unseen task are thin evidence for a
general rule. They are enough to say that chapter 29's 65.4% wasn't the ceiling,
and that its gain on unseen questions depends on the seed: 19 points with one,
8 with the other.

**Memory** fell less than you might hope. The peak went from 19.4 GB to 15.0 GB
and a step from 1.62 s to about 1.33 s. The optimizer and gradients shrink from
5.9 GB to 0.1 GB, but the activations, which backward needs in both cases, are
most of the total with our batches. LoRA pays most when the model is big and the
batch small.

### Is the change really of low rank?

LoRA bet that it would be. We can check, since we have the model both before and
after. For each of the 168 matrices inside the model's 24 blocks (seven in
each), take D, compute its singular values (chapter 3), and see how much of D's squared
size the first r directions hold:

| | size of D, relative to W | r = 1 | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| full fine-tune, seed 0 | 0.8% | 15% | 34% | 55% | 77% | 93% |
| full fine-tune, seed 1 | 0.8% | 15% | 34% | 55% | 77% | 93% |
| LoRA, rank 16 | 2.2% | 33% | 66% | 99% | 99% | 100% |

(LoRA's missing 1% is most likely rounding: I saved the merged model in 16 bits.)

**The full change isn't of low rank.** Sixteen directions hold only 55% of it,
and it takes about 160 to reach 90%. Biderman et al. report the same for their
models: full fine-tuning learns changes of a rank 10 to 100 times higher than
LoRA usually gets. So LoRA doesn't work by *finding the same change* in a
compact form. It finds another change, almost three times larger and squeezed
into 16 directions, that does the trained tasks as well. That is less strange
than it sounds. The loss pins down only what the outputs should be on the
training examples, and many different D's give those. Part of the full D may
even be accidental, since Adam moves every weight by about the learning rate
whether its gradient matters or not (I haven't tested that).

## Quantization: smaller numbers

### Integers and a scale

A 16-bit float can be tiny or huge, and the weights of one matrix need neither
extreme: they are all of a similar size. So keep small integers, and one float
to scale them:

    w ≈ s · q        q an integer of b bits, from −2^(b−1) to 2^(b−1) − 1

With 4 bits, q goes from −8 to 7. To find s, take the entry farthest from zero and
map it to −8. (The integers reach one step further on the negative side; if that
entry is positive, s is negative.) Every other entry is divided by s and rounded.

**How large is the error?** Rounding moves a number by at most half a step, s/2.
If all positions between two steps are equally likely, the typical (root mean
square) error is s/√12. And s is the largest entry divided by 2^(b−1). So

    typical error ≈ (largest entry) / (2^(b−1) · √12)

The 2^(b−1) in the denominator says that **each bit you remove doubles the
error**. And since the error depends on the *largest* entry, one large weight
makes the step coarse for every other weight that shares its scale.

**Blocks.** That is why formats like GGUF's use a scale for every 32 weights and
not one for the matrix. The scale costs 16 bits per 32 weights, half a bit each,
so "4 bits" really means 4.5. A large weight then spoils 31 neighbours instead
of millions.

### Build it: rounding to blocks

Save as `python/mine/blocks.py`:

```python
import numpy as np

def quantize(w, bits, block=32):
    """One scale per block; the entry farthest from zero becomes -2^(bits-1)."""
    w = w.reshape(-1, block)
    far = np.take_along_axis(w, np.abs(w).argmax(axis=1, keepdims=True), axis=1)
    low = -2**(bits - 1)
    scale = far / low
    return np.clip(np.rint(w / scale), low, -low - 1), scale

w = np.array([0.31, -0.08, 0.02, -0.56, 0.44, 0.0, -0.21, 0.13])
q, scale = quantize(w, 4, block=8)
print("weights ", w)
print("integers", q[0].astype(int), " scale", scale[0, 0].round(4))
print("back    ", (q * scale)[0].round(2))

def error(w, bits, block):
    q, scale = quantize(w, bits, block)
    return np.linalg.norm(q * scale - w.reshape(-1, block)) / np.linalg.norm(w)

rng = np.random.default_rng(0)
plain = rng.normal(size=4096 * 32)
spiky = plain.copy()
spiky[::1024] *= 20  # one weight in 1024 is 20 times larger
print("\nrelative error        8 bits  6 bits  4 bits  3 bits  2 bits")
for name, w in [("normal weights", plain), ("with outliers", spiky)]:
    for block in (32, len(w)):
        label = f"{name}, " + ("blocks" if block == 32 else "one scale")
        print(f"{label:26}" + "  ".join(f"{error(w, b, block):6.1%}" for b in (8, 6, 4, 3, 2)))
```

```
$ uv run mine/blocks.py
weights  [ 0.31 -0.08  0.02 -0.56  0.44  0.   -0.21  0.13]
integers [ 4 -1  0 -8  6  0 -3  2]  scale 0.07
back     [ 0.28 -0.07  0.   -0.56  0.42  0.   -0.21  0.14]

relative error        8 bits  6 bits  4 bits  3 bits  2 bits
normal weights, blocks      0.5%    2.1%    8.6%   17.5%   36.3%
normal weights, one scale   1.1%    4.3%   17.0%   34.1%   67.0%
with outliers, blocks       0.8%    3.0%   11.1%   18.7%   34.0%
with outliers, one scale   10.1%   40.3%   87.4%   88.1%   89.9%
```

Check the 8.6% against the formula. In a block of 32 normal numbers, the largest
is typically 2.4 times the standard deviation: 2.4 / (8 · 3.46) = 8.7%. And
reading from right to left the error halves with each bit: 36, 17.5, 8.6, then
2.1 and 0.5, a quarter each time, because those columns are two bits apart.

The last row is the lesson about outliers, and it is a harsh one. One weight in
a thousand is 20 times larger, and with one scale for all, 4 bits leave an error
of 87%: every ordinary weight was rounded to zero. Blocks bring it down to 11%.

### Results: fine until it isn't

`quantize.py` rounds all 169 matrices of chapter 29's fully fine-tuned model (the
168 inside its blocks, plus the embedding table) and
runs the test again. The rounded numbers are written back as floats, so this
measures damage and size, not speed. The size counts every block's 16-bit
scale, and the error of the weights is a relative error, as in *Build it*. The
16-bit row is the model as saved, in 16 bits. Chapter 29 scored it before
saving, with 32-bit weights, which is most likely why its yes/no figure differs
by 0.2 points.

| bits | size | error of the weights | yes/no | choice | score | **unseen** |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 988 MB | | 79.3% | 98.9% | 65.9% | 65.4% |
| 8 | 525 MB | 0.6% | 79.6% | 98.9% | 65.5% | 65.8% |
| 6 | 401 MB | 2.3% | 79.6% | 98.9% | 65.5% | 68.1% |
| 5 | 340 MB | 4.6% | 79.7% | 98.9% | 65.9% | 60.8% |
| 4 | 278 MB | 9.2% | 79.9% | 98.8% | 65.9% | 56.0% |
| 3 | 216 MB | 18.5% | 76.9% | 97.4% | 65.5% | 36.0% |
| 2 | 155 MB | 37.7% | 47.1% | 13.3% | 56.8% | 13.7% |

<!-- figure: bits | Accuracy against bits per weight. The trained tasks survive 4 bits, and the unseen one starts to fall at 5. -->

The error doubles with every bit, as it should. The trained tasks don't notice
until 3 bits; at 4 bits the weights are off by 9% on average and accuracy
doesn't budge, because errors in different weights are nearly independent, and
in a sum of 896 products they mostly cancel.

The unseen task tells another story. It has lost 9 points at 4 bits and nearly
half its accuracy at 3, and if I had tested only what I trained on, I would have
called 4 bits free. **Test a compressed model on what you care about, not on
what it finds easy.** At 2 bits, "unseen" and "choice" are down to the level of
guessing (12.5% and 15.0% in chapter 29's table).

(And the 68.1% at 6 bits? Not an improvement to rely on. It is 27 questions of
1,000, and nothing about rounding should help.)

### Doing better than rounding

My rounding looks at each weight and nothing else, which is about the least a
quantizer can do. The methods used in practice look at the data:

- **GPTQ** (Frantar et al., 2022) rounds the weights of a layer one group after another and
  adjusts those that are still left, so that the layer's *output* on sample
  inputs changes as little as possible. The error of the output is what matters.
- **AWQ** (Lin et al., 2023) finds the few input channels with large activations,
  and scales their weights up before rounding, so that they lose less.
- **LLM.int8()** (Dettmers et al., 2022) found that large models have a few outlier
  features, and computes those in 16 bits and all others in 8.
- **Training with rounding in the loop.** The function round() is a staircase: its
  derivative is 0 almost everywhere, and chapter 5 would send back nothing. The usual trick, the
  *straight-through estimator*, rounds in the forward pass and pretends in the backward
  pass that it didn't. BitNet b1.58 trains models this way, with weights that are
  only −1, 0 or 1.

**Is it faster?** Generating a token reads every weight once (chapter 22), so its
time is at least the model's size divided by the bandwidth. A 7B model takes 14 GB
in 16 bits and 3.9 GB in 4.5 bits. At 60 GB/s that is at most 4 or 15 tokens per
second. The integers are turned back into floats inside the kernel, on numbers
that have already arrived, so the extra arithmetic hides behind the memory. For
the matrix products of training, which are limited by arithmetic (chapter 16), the
same trick gains much less.

## Both together: QLoRA

The two halves of this chapter fit together almost suspiciously well.
Quantization makes frozen weights small, and LoRA makes training work with
weights that stay frozen. QLoRA (Dettmers et al., 2023) combines them: keep W in
4 bits, and train A and B as floats beside it. Gradients only have to pass
*through* W, never into it, so its integers never need updating. The authors
fine-tuned a 65B model on a single GPU with 48 GB; in 32-bit floats with Adam,
the full fine-tune would take 65 · 16 = 1,040 GB.

For our small model the activations would dominate again. QLoRA's arithmetic is
for models that don't fit any other way.

## Which one, when

LoRA changes what a fine-tune costs to *train*. Quantization changes what the
result costs to *run*. QLoRA uses the second to help the first.

For training, my advice is to decide in this order. A full fine-tune with Adam
needs 16 bytes per weight before the activations. If that fits and the task needs much new
knowledge, use it: it learns more of the new material than LoRA. If the task is
narrow, or the full fine-tune doesn't fit, use LoRA. It saves the gradients and
Adam's averages but not the activations, so it helps most with a big model and
small batches. If even the frozen weights in 16 bits don't fit, use QLoRA.

For running, choose the fewest bits that the task you care about survives, and
find out by scoring that task: here 4 bits left the trained tasks untouched and
cost the unseen one 9 points. The table sums up each choice and the evidence
for it.

| you want to | use | the evidence in this chapter |
|---|---|---|
| teach a style or a narrow task, with a few thousand examples | LoRA | as good as the full fine-tune on our trained tasks, better on the unseen one |
| teach much new knowledge, with much data and memory | a full fine-tune | Biderman et al.: it learns more of the new material |
| fine-tune a model that barely fits | QLoRA | the frozen weights stay in 4 bits; gradients only pass through them |
| run a bigger model, or run it faster | 4 to 6 bits, tested on your own task | the trained tasks survived 4 bits; the unseen one started to fall at 5 |
| many variants of one model | one base, one LoRA for each | a correction is 35 MB, the model 988 MB |

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-30).

- **P1.** A matrix is 4,096 × 4,096. How many numbers does LoRA train at r = 16? What
  share of the matrix is that?
- **P2.** Quantize the block (0.62, −0.27, 0.12, −0.80) to 4 bits and to 3: give the
  scale, the integers and the numbers you get back.
- **P3.** B and A both start at zero. What are their gradients in the first step? And in the
  hundredth?
- **P4.** How much memory do the weights of a 70B model need in 16 bits, and in 4 bits with a
  16-bit scale per 32 weights?
- **I1.** The matrix D has the rows (3.2, 0.4) and (5.9, 2.3). Find its singular values. How
  much of its squared size is in the first direction? Build the best D of rank 1 and
  look at what is lost.

## Exercises

1. **Ranks.** Run `system_one.py` with `--lora` 1, 4 and 64. Where do the trained
   tasks start to suffer? Does the unseen task prefer a small rank?
2. **Cut the full change.** Take D of the full fine-tune, keep its first 16 directions, and
   add them to the original model. Is the result as good as LoRA's, which had 16
   directions from the start?
3. **Does LoRA survive rounding better?** Quantize the merged LoRA model (`--model
   system_one_lora`). Does its unseen task also fall at 5 bits?
4. **Block size.** Change `BLOCK` to 8, 128 and 896 and compare at the same
   *total* number of bits per weight, scales included.
5. **Which matrices are fragile?** Quantize to 3 bits only attention, only the feed-forward
   layers, or only the embedding table. Which one costs the unseen task most?
6. **A better scale.** Try 20 scales a bit smaller than ours for each block,
   clip what doesn't fit, and keep the one with the least squared error. How much
   does it gain at 3 bits?
7. **LoRA on our engine.** Add A and B to chapter 20's transformer. The tape has
   every op you need. Check the gradients of A and B as in chapter 6.

## Further reading

- Hu et al., "LoRA: low-rank adaptation of large language models", 2021. <https://arxiv.org/abs/2106.09685>
- Aghajanyan, Zettlemoyer and Gupta, "Intrinsic dimensionality explains the effectiveness of language model fine-tuning", 2020. <https://arxiv.org/abs/2012.13255>
- Biderman et al., "LoRA learns less and forgets less", 2024. <https://arxiv.org/abs/2405.09673>
- Dettmers et al., "QLoRA: efficient finetuning of quantized LLMs", 2023. <https://arxiv.org/abs/2305.14314>
- Dettmers et al., "LLM.int8(): 8-bit matrix multiplication for transformers at scale", 2022. <https://arxiv.org/abs/2208.07339>
- Frantar et al., "GPTQ: accurate post-training quantization for generative pre-trained transformers", 2022. <https://arxiv.org/abs/2210.17323>
- Lin et al., "AWQ: activation-aware weight quantization for LLM compression and acceleration", 2023. <https://arxiv.org/abs/2306.00978>
- Ma et al., "The era of 1-bit LLMs: all large language models are in 1.58 bits", 2024. BitNet b1.58. <https://arxiv.org/abs/2402.17764>
