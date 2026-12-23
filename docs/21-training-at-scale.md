# 21. Training at scale

The tiny model trains with a loop like the perceptron's. Real training adds a
list of techniques. The most important one is worth building.

## One step size doesn't fit all

Gradient descent multiplies every gradient by the same learning rate. If one
parameter's slope is a million times another's, no rate suits both: the
steep one diverges long before the flat one moves (chapter 2).

**Adam** gives each parameter its own scale. It keeps two running averages, of
the gradient (m) and of the squared gradient (v), and moves each parameter by

    lr · m / (√v + ε)

Dividing by √v cancels the gradient's size, so every parameter moves about lr
per step, steep or flat. Averaging m also smooths the noise between batches.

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
had solved the steep parameter and moved the flat one by 0.1% of the way.

The rest is a useful disappointment. On our copying model Adam isn't better:
gradient descent with a good learning rate does as well. The model has one
layer, carefully scaled starting weights, and an RMSNorm that evens out sizes,
so its slopes are similar already. Adam earns its place in deep models, where
they aren't, and where nobody can afford to search for a good rate. And look at
the spread between seeds before concluding anything from one run.

## The rest of the list

These all show up in `python/llm/distill.py` (chapter 27):

- **AdamW** is Adam with weight decay (a pull toward zero), applied to weight
  matrices only.
- **Learning-rate schedule.** Warm up linearly for the first few percent of
  steps (Adam's averages start out noisy), then decay along a cosine.
- **Batches and gradient accumulation.** The gradient of a batch is the
  average over its examples. When a batch doesn't fit in memory, run it in
  pieces and add the gradients. Weight every token equally in the step, not
  per piece.
- **Gradient clipping.** If the gradient's overall length exceeds 1, scale it
  down to 1. One bad batch then can't wreck the model.
- **Mixed precision.** Matrix products in **bf16** (16-bit floats with
  float32's exponent range): half the memory traffic, and much faster on
  matrix hardware. The weights and optimizer state stay in float32.
- **Activation checkpointing.** The backward pass needs the forward pass's
  intermediate values (activations), which dominate memory for long
  sequences. Keep only each block's input, and recompute the rest during the
  backward pass: about 30% more compute for a fraction of the memory.
- **Chunked loss.** The logits for 8k positions over a 248k vocabulary would
  take 8 GB in float32. Compute the output layer and the loss a chunk of
  positions at a time, recomputed in the backward pass. This is the fusion
  idea of chapter 15 again: don't store what you can cheaply recompute.
- **Evaluation** on held-out data the model never trained on. Training loss
  alone can't tell learning from memorizing.

<!-- figure: schedule | The learning-rate schedule of the distillation run (distill.py's lr_at): a linear warmup over the first 5% of steps, then a cosine down to 10% of the peak learning rate of 3·10⁻⁵. -->

## Measure on text the model hasn't seen

The bigram model of chapter 17 reached 0.94 nats on the text it was counted
from. A table with a row for every earlier *sentence* would reach nearly 0
there and be useless anywhere else. So keep some data aside, never train on it,
and trust only the loss there. While both losses fall, the model is learning.
When the training loss falls and the other one doesn't, it is memorizing
(**overfitting**): get more data, use a smaller model, or stop. Chapter 20's
table shows the beginning of it.

Keep a third set if you use the second to choose settings. After a hundred
experiments judged on the same held-out text, you have fitted your *choices* to
it.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-21).

- **P1.** Adam's first step, with both bias corrections: how far does a weight move
  if its gradient is 0.001? And if it is 1,000?
- **P2.** A gradient is (3, 4), and clipping allows a length of 1. What is left? What
  did clipping keep?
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
