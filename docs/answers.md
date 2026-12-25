# Answers to the warm-ups

Chapters 1 to 33 have warm-ups, for pen and paper (P) and for the Python
interpreter (I). Try them before you look here: the answers are short, and
it is tempting to read one and believe you would have got there. The exercises
that follow the warm-ups in each chapter are open-ended and have no answers.

The sessions below start with `uv run python` in the `python/` folder. A test
(`python/tests/test_answers.py`) runs every one of them and compares the
output, so what you see here is what Python printed. Within a chapter, later
sessions use names from earlier ones.

## Chapter 1

**P1.** z = 2·1 − 1·2 + 0.5 = 0.5, and σ(0.5) ≈ 0.62. The answer is ½ where z = 0:
2 − x₂ + 0.5 = 0, so x₂ = 2.5.

**P2.** The errors are −0.5, 0 and −1. The loss is (0.25 + 0 + 1) / 3 ≈ 0.417.
Correct the third: the loss falls to 0.25 / 3 ≈ 0.083. Correcting the first would
leave 0.333. Squaring makes the largest mistake the most expensive.

**P3.** 1 − 1/(1 + e⁻ᶻ) = e⁻ᶻ/(1 + e⁻ᶻ). Multiply top and bottom by eᶻ: 1/(eᶻ + 1),
which is σ(−z).

**I1.** 37. There e⁻ᶻ is smaller than half the gap between 1 and the next float64,
so 1 + e⁻ᶻ rounds to 1.

```pycon
>>> import math
>>> def sigmoid(z): return 1 / (1 + math.exp(-z))
>>> round(sigmoid(0.5), 4)
0.6225
>>> next(z for z in range(100) if sigmoid(z) == 1)
37
```

## Chapter 2

**P1.** The gradient is 2(w − 3), so a step is w ← w − 0.2(w − 3). That gives 0.6,
1.08 and 1.464. The distance to 3 is multiplied by 0.8 each time.

**P2.** A step multiplies the distance by 1 − 2·lr. With lr = 0.5 that is 0: one step.
With lr = 1 it is −1, and w jumps between 0 and 6 forever. Above 1 it moves further
away each time.

**I1.** 0.1 and 0.9 end in the same place: their factors are 0.8 and −0.8, and after
an even number of steps the sign is gone.

```pycon
>>> def descend(lr, steps):
...     w = 0.0
...     for _ in range(steps):
...         w = w - lr * 2 * (w - 3)
...     return w
>>> [round(descend(0.1, n), 3) for n in (1, 2, 3)]
[0.6, 1.08, 1.464]
>>> for lr in (0.1, 0.5, 0.9, 1.0, 1.1):
...     print(lr, round(descend(lr, 20), 3))
0.1 2.965
0.5 3.0
0.9 2.965
1.0 0.0
1.1 -112.013
```

## Chapter 3

**P1.** By rows: 10 + 2 = 12, 30 + 4 = 34, 50 + 6 = 56. By columns:
10·(1, 3, 5) + 1·(2, 4, 6) = (12, 34, 56).

**P2.** (A·B)·x takes 1,000³ + 1,000² = 1,001,000,000. A·(B·x) gets the same
answer with 2 · 1,000² = 2,000,000, about 500 times fewer.

**P3.** 10·3 + 2 = 32. Position 100 is 33·3 + 1: entry (33, 1).

**I1.** They aren't equal. `reshape` keeps the numbers in their order in memory and
cuts them differently. `.T` makes rows out of columns.

```pycon
>>> import numpy as np
>>> A = np.arange(6).reshape(2, 3)
>>> A.T.tolist()
[[0, 3], [1, 4], [2, 5]]
>>> A.reshape(3, 2).tolist()
[[0, 1], [2, 3], [4, 5]]
>>> (np.array([[1, 2], [3, 4], [5, 6]]) @ [10, 1]).tolist()
[12, 34, 56]
```

## Chapter 4

**P1.** Node 3 uses node 0 again:

| node | operation | inputs | value |
|---:|---|---|---:|
| 0 | input a | | 2 |
| 1 | input b | | 3 |
| 2 | mul | 0, 1 | 6 |
| 3 | add | 2, 0 | 8 |
| 4 | mul | 3, 3 | 64 |

**P2.** Three: two products and a sum. Two if the product is recorded once.

**I1.**

```pycon
>>> tape = [("input", 2), ("input", 3), ("mul", 0, 1), ("add", 2, 0), ("mul", 3, 3)]
>>> values = []
>>> for op, *args in tape:
...     if op == "input": values.append(args[0])
...     if op == "mul": values.append(values[args[0]] * values[args[1]])
...     if op == "add": values.append(values[args[0]] + values[args[1]])
>>> values
[2, 3, 6, 8, 64]
```

## Chapter 5

**P1.** Node 4 is node 3 times itself, so node 3 receives 8 + 8 = 16. The sum passes
16 to node 2 and 16 to a. The product passes 16·3 = 48 to a and 16·2 = 32 to b. Node a
has two contributions: 16 + 48 = 64. The gradient of b is 32. (Node 3 also receives
two, both from the same product.)

**P2.** x̄ must be `[3]`: Aᵀ·ȳ is `[3, 64] · [64]`. Ā must be `[64, 3]`: the outer
product of ȳ and x. A wrong rule can still pass a shape check, though most wrong
rules fail it.

**I1.**

```pycon
>>> def f(a, b): return (a * b + a) ** 2
>>> h = 1e-5
>>> round((f(2 + h, 3) - f(2 - h, 3)) / (2 * h), 4)
64.0
>>> round((f(2, 3 + h) - f(2, 3 - h)) / (2 * h), 4)
32.0
```

## Chapter 6

**P1.** 2²⁴ + 1 = 16,777,217, which needs 25 binary digits. Just above 1 the gap is
2⁻²³ ≈ 1.2 · 10⁻⁷. 1,000 lies between 2⁹ and 2¹⁰, so there the gap is
2⁹⁻²³ = 2⁻¹⁴ ≈ 6.1 · 10⁻⁵.

```pycon
>>> import numpy as np
>>> int(np.float32(16_777_217))
16777216
>>> float(np.spacing(np.float32(1000)))
6.103515625e-05
```

**I1.** `True`, then `False`. 0.5, 0.25 and 0.75 are sums of powers of two and are
stored exactly. 0.1, 0.2 and 0.3 aren't, and their rounding errors don't match.

```pycon
>>> 0.5 + 0.25 == 0.75, 0.1 + 0.2 == 0.3
(True, False)
```

**I2.** 0 and 1. Near 10⁸ neighbouring float32 values are 8 apart, so adding 1 to 10⁸
changes nothing, and the same three numbers sum to 0 or to 1 depending on their order.

```pycon
>>> big = np.float32(1e8)
>>> float(big + 1 - big), float(big - big + 1)
(0.0, 1.0)
```

**I3.** e¹⁰⁰⁰ is too large even for float64 and becomes infinity, and infinity divided
by infinity is "not a number". Subtracting the largest score changes no probability and
makes every exponent 0 or less.

```pycon
>>> z = np.array([1000.0, 1001.0])
>>> with np.errstate(all="ignore"):
...     print(np.exp(z) / np.exp(z).sum())
[nan nan]
>>> e = np.exp(z - z.max())
>>> (e / e.sum()).round(4).tolist()
[0.2689, 0.7311]
```

## Chapter 7

**P1.** With b = −0.5 the first neuron says "at least one", and with b = −1.5 the second
says "both". The output is step(h₁ − h₂ − 0.5): at least one, but not both.

| x₁ | x₂ | h₁ | h₂ | output |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 | 0 |

**P2.** The four conditions are b ≤ 0, w₁ + b > 0, w₂ + b > 0 and w₁ + w₂ + b ≤ 0.
Adding the middle two gives w₁ + w₂ + 2b > 0. Adding the outer two gives
w₁ + w₂ + 2b ≤ 0. Both can't be true.

**P3.** 1 at an output of 0, and 1 − 0.81 = 0.19 at 0.9. The closer a neuron is to ±1,
the slower it learns.

**I1.**

```pycon
>>> def step(z): return int(z > 0)
>>> def xor(a, b): return step(step(a + b - 0.5) - step(a + b - 1.5) - 0.5)
>>> [xor(a, b) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]]
[0, 1, 1, 0]
```

## Chapter 8

**P1.** Reading takes 0.4 / 200 = 2 ms and computing 0.2 / 2,000 = 0.1 ms, so at least
2 ms: memory decides. With 8 GFLOP, computing takes 4 ms and decides. The limit changes
at 2,000 / 200 = 10 FLOP per byte. The second kernel does 20, the first 0.5.

**P2.** 10⁶ · 256 · 4 bytes = 1.024 GB, which takes 5.12 ms. fp16 halves the bytes and
the time: 2.56 ms.

**I1.** The result depends on your machine. The array is 0.4 GB, so 0.02 s would be
20 GB/s. Expect less than the advertised bandwidth: this sum runs on one core, and one
core usually can't keep the whole memory system busy.

```python
import time
import numpy as np

x = np.ones(100_000_000, np.float32)
for _ in range(5):
    start = time.perf_counter()
    x.sum()
    print(x.nbytes / (time.perf_counter() - start) / 1e9, "GB/s")
```

## Chapter 9

**P1.** The work is 7 additions and the span 3 levels. For 1,024 numbers, the work is
1,023 and the span 10.

**P2.** 1 / (0.05 + 0.95 / 64) ≈ 15.4. With infinitely many lanes, 1 / 0.05 = 20.

**P3.** By Little's law, 500 · 10⁹ · 300 · 10⁻⁹ = 150,000 bytes, or about 2,340 cache
lines. One reader that waits for each answer would get 64 bytes every 300 ns:
0.21 GB/s.

**I1.** The levels are a, b | c, e | d | f. The work is 6 and the span 4.

```pycon
>>> needs = {"a": [], "b": [], "c": ["a", "b"], "d": ["c"], "e": ["a"], "f": ["d", "e"]}
>>> level = {}
>>> for task, before in needs.items():  # every task comes after what it needs
...     level[task] = 1 + max((level[b] for b in before), default=0)
>>> level
{'a': 1, 'b': 1, 'c': 2, 'd': 3, 'e': 2, 'f': 4}
>>> round(1 / (0.05 + 0.95 / 64), 2)
15.42
```

## Chapter 10

**P1.** 1,000,000 / 256 = 3,906.25, so 3,907 workgroups. They have 1,000,192 lanes, and
192 of the last workgroup's do nothing.

**P2.** 10 if all take the short side. 40 as soon as a single lane takes the long one:
the subgroup runs both sides, and each lane keeps the result it needs.

**P3.** 512 / 40 = 12.8, so 12 fit. One is busy for 100 cycles out of 600, so 6 are
enough. This kernel has registers to spare: it could keep more values instead of reading
them again.

**I1.** `n // 256 + 1` is wrong when n is a multiple of 256: it starts a workgroup with
nothing to do. If the kernel doesn't check its bounds, that workgroup touches memory past
the end.

```pycon
>>> [(n // 256 + 1, (n + 255) // 256) for n in (511, 512, 513)]
[(2, 2), (3, 2), (3, 3)]
>>> (1_000_000 + 255) // 256
3907
```

## Chapter 11

**P1.** Two: one before 3, which reads B and C, and one before 5, which reads D. The
barrier before 5 also covers E. Dispatch 4 reads only A, so it can run next to 3. A
barrier after every dispatch would make four.

**I1.** 1.0, and 1056964608.

```pycon
>>> import struct
>>> struct.unpack("<f", struct.pack("<I", 1065353216))[0]
1.0
>>> struct.unpack("<I", struct.pack("<f", 0.5))[0]
1056964608
```

## Chapter 12

**P1.** Three: 1,000,000 numbers become 3,907, then 16, then 1, rounding up each time.

**I1.** Once the running sum is large, 0.1 is only a few times larger than the gap
between neighbouring float32 values, and every addition rounds the same way. The errors pile
up to about 9%. In a tree, both sides of each addition are of similar size, and
each number goes through only a few additions.

```pycon
>>> import numpy as np
>>> x = np.full(10_000_000, 0.1, np.float32)
>>> int(np.cumsum(x)[-1])
1087937
>>> bool(abs(x.sum() - 1_000_000) < 1)
True
```

## Chapter 13

**P1.** z is level 1, d level 2, s and g level 3, L level 4. Three barriers, one
between each pair of neighbouring levels.

**P2.** d, on level 2, is the last to read z. s, on level 3, has the same shape, one
number per row, and could be written over z.

**I1.** z, d and g. Training needs the gradient; the loss is only there for us to watch.

```pycon
>>> inputs = {"z": [], "d": ["z"], "s": ["d"], "L": ["s"], "g": ["d"]}
>>> def needed(outputs, inputs):
...     found, todo = set(), list(outputs)
...     while todo:
...         node = todo.pop()
...         if node not in found:
...             found.add(node)
...             todo += inputs[node]
...     return found
>>> sorted(needed(["g"], inputs))
['d', 'g', 'z']
```

## Chapter 14

**P1.** The mean is 18 / 5 = 3.6 ms and the median 2.1 ms. No run took anything like
3.6 ms. The median describes the kernel; the 9.6 is probably something else the machine was
doing.

**P2.** The step takes 0.2 + 0.8 / 4 = 0.4 of its old time: 2.5 times as fast. This is
Amdahl's law again.

**I1.** The mean jumps to 20.88. The median doesn't move.

```pycon
>>> from statistics import mean, median
>>> runs = [2.1, 2.0, 2.2, 2.1, 9.6]
>>> round(mean(runs), 2), median(runs)
(3.6, 2.1)
>>> runs[-1] = 96
>>> round(mean(runs), 2), median(runs)
(20.88, 2.1)
```

## Chapter 15

**P1.** 512 MiB is 536,870,912 bytes. One pass takes 2.68 ms, two take 5.37 ms.

**P2.** Row (1, 2): z = 3, add (3, 6). Row (3, 4): z = 7, add (21, 28). The result is
(24, 34). Each row was read once.

**I1.**

```pycon
>>> import numpy as np
>>> def one_pass(X, w):
...     g = np.zeros(X.shape[1])
...     for row in X:
...         g += (row @ w) * row
...     return g
>>> one_pass(np.array([[1, 2], [3, 4]]), np.array([1, 1])).tolist()
[24.0, 34.0]
>>> rng = np.random.default_rng(0)
>>> X, w = rng.normal(size=(1000, 8)), rng.normal(size=8)
>>> np.allclose(one_pass(X, w), X.T @ (X @ w))
True
```

## Chapter 16

**P1.** 16 entries with 4 + 4 reads each: 128. With tiles, the result has 4 tiles, each
the sum of 2 products of tiles, and each product reads 4 + 4 numbers:
4 · 2 · 8 = 64. In general, with t × t tiles, 2n³ reads become 2n³ / t.

**P2.** 2 · 1,024³ numbers, at 4 bytes each, are 8.6 GB. Divided by 64, 134 MB. The
multiplications are the same.

**P3.** 32 KB are 8,192 numbers, and √(8,192 / 3) = 52.3, so tiles of 52. The product
reads 2 · 1,024³ / 52 ≈ 41 million numbers, instead of 2.1 billion. Four times the cache
doubles the tile and halves the reads.

**I1.** 8 pairs: 4 tiles in the result, 2 products each.

```pycon
>>> import numpy as np
>>> rng = np.random.default_rng(0)
>>> A, B, C = rng.normal(size=(8, 8)), rng.normal(size=(8, 8)), np.zeros((8, 8))
>>> pairs = 0
>>> for i in range(0, 8, 4):
...     for j in range(0, 8, 4):
...         for k in range(0, 8, 4):
...             C[i:i+4, j:j+4] += A[i:i+4, k:k+4] @ B[k:k+4, j:j+4]
...             pairs += 1
>>> pairs, np.allclose(C, A @ B)
(8, True)
>>> 2 * 1024**3 * 4, 2 * 1024**3 * 4 // 64
(8589934592, 134217728)
>>> t = int((32 * 1024 / 4 / 3) ** 0.5)
>>> t, 2 * 1024**3 // t
(52, 41297762)
```

## Chapter 17

**P1.** The entropy is ¾ · log₂(4/3) + ¼ · log₂ 4 ≈ 0.811 bits. The model pays 1 bit per
toss whatever happens, so its cross-entropy is 1 bit. The difference, 0.189 bits, is the
KL divergence.

**P2.** e^z is (1, 2, 1), so the probabilities are (¼, ½, ¼) and the loss is
ln 4 ≈ 1.386. The gradient is p − onehot = (−¾, ½, ¼). It adds up to 0 because adding the
same number to every score changes nothing.

**I1.**

```pycon
>>> import numpy as np
>>> def loss(z): return -np.log(np.exp(z[0]) / np.exp(z).sum())
>>> z, h = np.array([0, np.log(2), 0]), 1e-5
>>> [round(float(loss(z + h * e) - loss(z - h * e)) / (2 * h), 4) for e in np.eye(3)]
[-0.75, 0.5, 0.25]
>>> round(float(0.75 * np.log2(4 / 3) + 0.25 * np.log2(4)), 3)
0.811
```

## Chapter 18

**P1.** `ab` is the commonest pair (3 times), so round 1 gives `ab` `ab` `ab` `c`. Then
`ab` `ab` is the commonest (2 times, overlapping), and round 2 gives `abab` `ab` `c`. The
third `ab` has no partner left.

**P2.** Perplexity e^2.43 ≈ 11.4: as uncertain as a choice among 11 equally likely
characters. 2.43 / ln 2 ≈ 3.5 bits. Uniform guessing has a perplexity of 164.

**I1.** 5 characters but 6 bytes: `é` takes two in UTF-8. This emoji is one character
and four bytes. A tokenizer that starts from bytes needs only 256 tokens to be able to
write anything.

```pycon
>>> len("héllo"), len("héllo".encode())
(5, 6)
>>> len("\N{SLIGHTLY SMILING FACE}"), len("\N{SLIGHTLY SMILING FACE}".encode())
(1, 4)
>>> import math
>>> round(math.exp(2.43), 1), round(2.43 / math.log(2), 2)
(11.4, 3.51)
```

## Chapter 19

**P1.** The first token sees only itself: (1, 0, 0), output 4. The second has e^z = (3, 1):
(¾, ¼, 0), output 3 + 2 = 5. The third has (1, 2, 1): (¼, ½, ¼), output 1 + 4 + 0 = 5. The
high scores 9 and 5 don't matter, because the mask removes them.

**P2.** Row t keeps the scores for positions 0 to t, which is t + 1 of them, so
1 + 2 + … + T = T(T + 1) / 2. Twice the text makes about four times as many.

**I1.**

```pycon
>>> import numpy as np
>>> scores = np.array([[7, 2, 9], [np.log(3), 0, 5], [0, np.log(2), 0]])
>>> masked = np.where(np.tril(np.ones((3, 3))) == 1, scores, -np.inf)
>>> p = np.exp(masked) / np.exp(masked).sum(axis=1, keepdims=True)
>>> p.round(4).tolist()
[[1.0, 0.0, 0.0], [0.75, 0.25, 0.0], [0.25, 0.5, 0.25]]
>>> (p @ [4, 8, 0]).round(4).tolist()
[4.0, 5.0, 5.0]
```

## Chapter 20

**P1.** 0.0015, 0.003, and halfway down the cosine the middle of the two ends:
0.00165.

**P2.** ln 164 ≈ 5.10 nats. A new model should start near that. Far above it, the model is
confidently wrong before it has seen anything: look at the size of the starting weights,
then for a mistake in the loss.

**I1.** 0.0026, close to the top: a cosine leaves its ends slowly.

```pycon
>>> import math
>>> def rate(step, top=0.003, bottom=0.0003, warmup=100, end=1100):
...     if step < warmup:
...         return top * step / warmup
...     progress = (step - warmup) / (end - warmup)
...     return bottom + (top - bottom) * (1 + math.cos(math.pi * progress)) / 2
>>> [round(rate(s), 5) for s in (50, 100, 600, 350)]
[0.0015, 0.003, 0.00165, 0.0026]
>>> round(math.log(164), 2)
5.1
```

## Chapter 21

**P1.** By lr in both cases, against the gradient. After the corrections the first step is
lr · g / √(g²), which is lr times the sign of g. (ε makes it a tiny bit smaller.)

**P2.** The length is 5, so (0.6, 0.8). The direction is the same; only the length
changed.

**P3.** The gradient is 4 GB, and each GPU sends 2 · 7/8 of it: 7 GB, or 0.7 seconds.
With 16 it is 2 · 15/16, so 7.5 GB and 0.75 seconds. Twice the GPUs take twice the
examples per step and add only 0.05 seconds of sending.

**I1.** With a steady gradient every step is lr. When the sign flips, the running mean of
the gradients is close to 0 while the mean of their squares isn't, and the steps
shrink. Adam takes large steps only where the gradients agree.

```pycon
>>> def adam(gradients, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
...     w = m = v = 0.0
...     steps = []
...     for t, g in enumerate(gradients, 1):
...         m = b1 * m + (1 - b1) * g
...         v = b2 * v + (1 - b2) * g * g
...         step = -lr * (m / (1 - b1**t)) / ((v / (1 - b2**t)) ** 0.5 + eps)
...         w += step
...         steps.append(round(step, 4))
...     return steps
>>> adam([5, 5, 5])
[-0.1, -0.1, -0.1]
>>> adam([5, -5, 5])
[-0.1, 0.0053, -0.0336]
>>> adam([0.001]), adam([1000])
([-0.1], [-0.1])
```

## Chapter 22

**P1.** Top-k keeps the first two: 0.5 / 0.7 ≈ 0.714 and 0.286. Top-p needs three, because
0.5 + 0.2 = 0.7 isn't enough and 0.85 is: 0.588, 0.235 and 0.176.

**P2.** 24 · 2 · 1,024 · 4,096 · 2 bytes = 402,653,184 bytes, or 384 MiB, for one
conversation.

**P3.** 4 + 16 / 32 = 4.5 bits, so 4.5 GB.

**P4.** The weights are 35 GB, so at most 100 / 35 ≈ 2.9 tokens per second. More FLOP/s
change nothing there. Reading the prompt is limited by arithmetic, so that takes half
the time.

**I1.** Near 0, all the probability goes to the largest logit: (1, 0, 0).

```pycon
>>> import numpy as np
>>> z = np.array([2.0, 1.0, 0.0])
>>> for T in (0.5, 1, 2):
...     e = np.exp(z / T)
...     print(T, (e / e.sum()).round(3).tolist())
0.5 [0.867, 0.117, 0.016]
1 [0.665, 0.245, 0.09]
2 [0.506, 0.307, 0.186]
>>> 24 * 2 * 1024 * 4096 * 2 / 2**20
384.0
```

## Chapter 23

**P1.** 2 · 64 · 128 = 16,384 with full heads, 2 · 8 · 128 = 2,048 with 8 groups,
2 · 128 = 256 with one key and value, and 512 + 64 = 576 with the latent.

**P2.** L > L/128 + 131,072 means L > 131,072 · 128/127 ≈ 132,104. LongCat
starts at twice that, 256K, because the second step has its own overhead.

**P3.** Linear attention returns v₁ + v₂. The delta rule at β = 1 returns v₂:
the old value is gone. At β = ½, the first write leaves v₁/2, and the second moves
halfway from there to v₂: v₁/4 + v₂/2.

**I1.** Without the sink the three get ⅓ each, however low the scores. With it, they
share 5%, and the head says almost nothing.

```pycon
>>> import numpy as np
>>> e = np.exp(np.array([-4.0, -4.0, -4.0]))
>>> (e / e.sum()).round(3)
array([0.333, 0.333, 0.333])
>>> (e / (1 + e.sum())).round(3)
array([0.017, 0.017, 0.017])
>>> print(round(float(e.sum() / (1 + e.sum())), 3))
0.052
```

## Chapter 24

**P1.** 4 / 64 = 6.25%. The bias changes by 0.002 · (0.0625 − 0.1) = −0.000075: down,
because the expert is overloaded.

**P2.** 0.9 · 2 + 0.1 · 0 = 1.8, and 0.2. The sum stays 2. The difference shrinks by a
factor of 0.8 per layer, so after very many both hold 1.

**P3.** (1 − 0.8⁴) / 0.2 = 2.952 tokens. A round costs 1 + 3 · 0.1 = 1.3 big
runs, so it is 2.952 / 1.3 ≈ 2.27 times faster.

**I1.** A draft is accepted 70% of the time. After a rejection only token 0 is
left, the one the draft proposes too rarely.

```pycon
>>> import numpy as np
>>> p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
>>> accepted = np.minimum(p, q)
>>> print(round(float(accepted.sum()), 2))
0.7
>>> rest = np.maximum(p - q, 0)
>>> (rest / rest.sum()).round(2)
array([1., 0., 0.])
>>> (accepted + (1 - accepted.sum()) * rest / rest.sum()).round(2)
array([0.5, 0.3, 0.2])
```

## Chapter 25

**P1.** They share 6 shingles and hold 10 + 8 − 6 = 12 together, so J = 0.5. That is also
the chance of the same minimum.

**P2.** A band of 2 agrees with probability 0.25, so they meet with 1 − 0.75⁸ ≈ 0.90. At 0.1
it is 1 − 0.99⁸ ≈ 0.08. Bands this short miss few similar pairs, and let many dissimilar
ones through to the exact comparison.

**P3.** The text is 1,600 tokens. One batch costs 4 · 1,000 = 4,000, so 60% is padding. Two
batches cost 2 · 200 + 2 · 1,000 = 2,400: 33%. Packed, the first three fit in one row and the
long one fills another: 2,000, or 20%.

**I1.** 1 − (1 − s⁴)¹⁶ = ½ gives s = (1 − 2^(−1/16))^(1/4) ≈ 0.45.

```pycon
>>> def meet(s, bands, rows): return 1 - (1 - s**rows)**bands
>>> round(meet(0.5, 8, 2), 2), round(meet(0.1, 8, 2), 2)
(0.9, 0.08)
>>> s = (1 - 0.5**(1/16))**(1/4)
>>> round(s, 3), round(meet(s, 16, 4), 3)
(0.454, 0.5)
```

## Chapter 26

**P1.** Counting from 0, positions 4 and 5: `<assistant>` predicts `4`, and `4` predicts
`<end>`. The mask sits one place to the left of the words it is about. Put it on the words
themselves and nothing raises an error, but position 4 drops out and the model is never
taught how to begin an answer.

**P2.** 0.6 · ln(0.6/0.5) + 0.3 · ln(0.3/0.25) + 0.1 · ln(0.1/0.25) ≈ 0.072 nats.

**I1.** 0.095 nats. The tail bin hid that the student puts four times too much on one of the
two tokens. Merging tokens can only lower a KL divergence, so the KL we train on never
overstates the true one.

```pycon
>>> import numpy as np
>>> def kl(q, p): return round(float(np.sum(np.array(q) * np.log(np.array(q) / np.array(p)))), 4)
>>> kl([0.6, 0.3, 0.1], [0.5, 0.25, 0.25])
0.0725
>>> kl([0.6, 0.3, 0.05, 0.05], [0.5, 0.25, 0.2, 0.05])
0.0948
```

## Chapter 27

**P1.** The mean is 1. The squared differences are 4, 0, 1 and 1, so the standard
deviation is √1.5 ≈ 1.22. The advantages are 1.63, 0, −0.82 and −0.82. The answer that
earned the mean reward gets 0 and teaches nothing.

**P2.** e^(1/β) = 3, so the odds become 3 to 1: (¾, ¼). Its KL is
¾ ln 1.5 + ¼ ln 0.5 ≈ 0.131, and with β = 1/ln 3 ≈ 0.91 it scores
0.75 − 0.91 · 0.131 ≈ 0.631. Always A has a KL
of ln 2 and scores 1 − 0.91 · 0.693 ≈ 0.369. The pretrained model scores 0.5. With this β,
collapsing onto the best answer is worse than not training at all.

**P3.** The first token gives 11 · (½, −½) = (5.5, −5.5), the second 10 · (−½, ½) = (−5,
5). The average is (0.25, −0.25). With the mean of 10.5 subtracted, the rewards are ½
and −½, and *both* draws give (0.25, −0.25). The average is the same and the noise is
gone. With p = ½ the mean is also the best baseline of P4.

**P4.** The derivative of log p(answer) with respect to the logit is 1 − p for a 1 and −p
for a 0. A 1 contributes (r₁ − b)(1 − p) = (r₁ − (1 − p)r₁ − p·r₀)(1 − p) = p(1 − p)(r₁ − r₀).
A 0 contributes (r₀ − b)(−p) = (1 − p)(r₀ − r₁)(−p) = p(1 − p)(r₁ − r₀), the same. It is
also the exact gradient of the average reward p·r₁ + (1 − p)·r₀, because dp/dz = p(1 − p):
every draw gives the exact answer, and the noise within the row is 0. When p is close to
1, b is close to r₀, the reward of the rare answer.

**P5.** σ(2.0 − 0.5) = σ(1.5) ≈ 0.82. Adding 10 to both changes nothing: Bradley–Terry
sees only the difference.

**P6.** 1 − 1/16 − 1/16 = 0.875. For 10% and G = 8, 1 − 0.1⁸ − 0.9⁸ ≈ 0.57: in the other
43% of the groups all eight are wrong.

**P7.** The mean is 0.75 and the standard deviation √(0.75 · 0.25) ≈ 0.433. Right answers
get +0.58 and wrong ones −1.73. The rarer outcome pushes hardest: once a model is
usually right, it learns mostly from its mistakes.

**P8.** pass@1 is 4/16 = 0.25. pass@4 is 1 − C(12, 4)/C(16, 4) = 1 − 495/1,820 ≈ 0.73:
the chance that four attempts drawn from the sixteen aren't all among the twelve failures.

**I1.**

```pycon
>>> import numpy as np
>>> beta = 1 / np.log(3)
>>> p = np.arange(1, 1000) / 1000
>>> score = p - beta * (p * np.log(p / 0.5) + (1 - p) * np.log((1 - p) / 0.5))
>>> float(p[score.argmax()]), round(float(score.max()), 3)
(0.75, 0.631)
>>> round(float(1 - beta * np.log(2)), 3)
0.369
>>> r = np.array([3, 1, 0, 0])
>>> ((r - r.mean()) / r.std()).round(2).tolist()
[1.63, 0.0, -0.82, -0.82]
>>> s = np.array([[0.5, -0.5], [-0.5, 0.5]])
>>> r = np.array([[11.0], [10.0]])
>>> (r * s).tolist(), ((r - r.mean()) * s).tolist()
([[5.5, -5.5], [-5.0, 5.0]], [[0.25, -0.25], [0.25, -0.25]])
>>> round(float(1 / (1 + np.exp(-1.5))), 2)
0.82
```

**I2.** 14.

```pycon
>>> def useful(p, G): return 1 - p**G - (1 - p)**G
>>> round(useful(0.5, 4), 3), round(useful(0.1, 8), 3)
(0.875, 0.57)
>>> next(G for G in range(1, 100) if useful(0.05, G) >= 0.5)
14
```

**I3.** pass@1 goes from 0.0625 to 0.375, six times higher, and pass@16 stays at 0.5: the
problems solved in none of sixteen attempts are still unsolved. The model got sharper, not
broader, as in *Results on code*.

```pycon
>>> from math import comb
>>> def pass_at(n, c, k): return 1 - comb(n - c, k) / comb(n, k)
>>> pass_at(16, 4, 1), round(pass_at(16, 4, 4), 3)
(0.25, 0.728)
>>> def both(solved): return [float(np.mean([pass_at(16, c, k) for c in solved])) for k in (1, 16)]
>>> both([2, 0]), both([12, 0])
([0.0625, 0.5], [0.375, 0.5])
```

## Chapter 28

**P1.** GRPO gives each right attempt +1.73 and each wrong one −0.58 (chapter 27's table).
Rejection sampling gives the right ones 1 and the wrong ones 0, so it never pushes a wrong
attempt down; the wrong ones lose probability only because the right ones gain it. GRPO
lowers them directly.

**P2.** At least one of 8 attempts is kept with probability 1 − (1 − p)⁸: 0.34, 0.94 and 1.
A GRPO group has something to teach with probability 1 − p⁸ − (1 − p)⁸: 0.34, 0.94 and 0.
They differ by p⁸, which matters only near p = 1: a problem the model always solves still
feeds rejection sampling, and teaches GRPO nothing.

**P3.** 77/3,321 ≈ 2.3% of its sure labels are spam, against 514/3,800 ≈ 13.5% of the
messages. The next neuron learns from data in which spam is about six times rarer than it
really is, so it calls fewer messages spam, is sure of fewer still, and the share falls
again in the next round.

**I1.** The two differ most at p = 1, where the difference is 1. Below p = 0.5 they differ
by less than 0.004.

```pycon
>>> import numpy as np
>>> p = np.arange(1, 21) / 20
>>> kept = 1 - (1 - p)**8
>>> useful = kept - p**8
>>> [round(float(x), 3) for x in kept[[0, 5, 19]]]
[0.337, 0.942, 1.0]
>>> float(p[np.argmax(kept - useful)]), round(float((kept - useful)[9]), 4)
(1.0, 0.0039)
>>> round(77 / 3321, 3), round(514 / 3800, 3)
(0.023, 0.135)
```

## Chapter 29

**P1.** In the first group it says 0.9 and is right 0.8 of the time: a gap of 0.1. In the
second it says 0.6 and is right 0.4 of the time: 0.2. Each holds half of the questions, so
the ECE is 0.15.

**P2.** The likeliest level is 2. The average is 0.2 + 0.8 + 0.9 = 1.9.

**P3.** σ(2) ≈ 88%, and σ(1) ≈ 73% after dividing by 2. The answer can't change: a
positive temperature keeps the order of the logits.

**I1.** Get three of the second five right instead of two. Then the gap there is 0.

```pycon
>>> def ece(groups):  # (how many, how sure, how many right)
...     total = sum(n for n, _, _ in groups)
...     return round(sum(n / total * abs(sure - right / n) for n, sure, right in groups), 4)
>>> ece([(5, 0.9, 4), (5, 0.6, 2)])
0.15
>>> ece([(5, 0.9, 4), (5, 0.6, 3)])
0.05
>>> import math
>>> [round(1 / (1 + math.exp(-z)), 2) for z in (2, 1)]
[0.88, 0.73]
```

## Chapter 30

**P1.** 2 · 4,096 · 16 = 131,072 numbers, 1/128 of the matrix, or 0.8%.

**P2.** With 4 bits, s = −0.80/−8 = 0.1, the integers are 6, −3, 1, −8, and you get back 0.6,
−0.3, 0.1, −0.8. With 3 bits, s = 0.2, the integers are 3, −1, 1, −4, and you get back 0.6,
−0.2, 0.2, −0.8. The largest entry is always exact.

**P3.** Zero, both times. Each gradient has the other matrix as a factor, so neither ever
moves. That is why A starts random.

**P4.** 140 GB, and 70 · 4.5 / 8 ≈ 39 GB.

**I1.** The singular values are 7.07 and 0.71, and the first direction holds 99% of the squared size. What
is lost has the size of the second singular value.

```pycon
>>> import numpy as np
>>> D = np.array([[3.2, 0.4], [5.9, 2.3]])
>>> U, s, Vt = np.linalg.svd(D)
>>> s.round(3).tolist(), round(float(s[0]**2 / (s**2).sum()), 3)
([7.071, 0.707], 0.99)
>>> best = s[0] * np.outer(U[:, 0], Vt[0])
>>> (best.round(3) + 0).tolist()
[[3.0, 1.0], [6.0, 2.0]]
>>> round(float(np.linalg.norm(D - best)), 3)
0.707
```

## Chapter 31

**P1.** Plain fine-tuning on the 300 replies. The model already has the skill and
lacks only the shape, which is what fine-tuning teaches cheaply. RL would need a
reward for tone: no program checks tone, and a reward model would need comparisons
you don't have.

**P2.** A group of 8 at p = 0.02 has something to teach with probability
1 − 0.02⁸ − 0.98⁸ ≈ 0.15, so 85 groups in 100 would be wasted. With 16 attempts,
rejection sampling keeps at least one passing answer for 30% of the problems. Start with
it (or with groups of 32, useful 48 times in 100), raise the first-try rate, then switch
to RL.

**P3.** Probably not. With 300 questions each score has a standard error of about 2.3
points, and the difference of two independent scores about 3.3: one point is well inside
the noise. Since both models answered the same questions, a sharper test counts only the
questions on which they disagree.

**I1.**

```pycon
>>> import math
>>> def useful(p, G): return 1 - p**G - (1 - p)**G
>>> round(useful(0.02, 8), 3), round(useful(0.02, 32), 3)
(0.149, 0.476)
>>> se = lambda p, n: math.sqrt(p * (1 - p) / n)
>>> round(se(0.80, 300), 4), round(se(0.79, 300), 4), round(math.hypot(se(0.80, 300), se(0.79, 300)), 4)
(0.0231, 0.0235, 0.033)
```

## Chapter 32

**P1.** `diff` gives (1·x + x·1) + (0·x + 3·1). `simplify` removes the ones and the zero,
which leaves (x + x) + 3, and at x = 2 that is 7. It doesn't write 2·x: nobody gave it a
rule for that.

**I1.** Python computes the same thing, but if you forget a case or misspell `"mul"`, it
doesn't notice until a formula contains it. Lean refuses a `match` with a missing case,
and it can check a proof that `simplify` never changes a value.

```pycon
>>> def diff(e):
...     if e == "x": return 1
...     if isinstance(e, int): return 0
...     op, a, b = e
...     if op == "add": return ("add", diff(a), diff(b))
...     if op == "mul": return ("add", ("mul", diff(a), b), ("mul", a, diff(b)))
>>> diff(("mul", "x", "x"))
('add', ('mul', 1, 'x'), ('mul', 'x', 1))
>>> def value(e, x):
...     if e == "x": return x
...     if isinstance(e, int): return e
...     op, a, b = e
...     return value(a, x) + value(b, x) if op == "add" else value(a, x) * value(b, x)
>>> value(diff(("add", ("mul", "x", "x"), ("mul", 3, "x"))), 2)
7
```

## Chapter 33

**I1.** One added space changes the whole hash. If any input of a build changes, its path
changes too, and two builds that end up at the same path were made from the same inputs.
Nix can then reuse a result, or download it, without building it again.

```pycon
>>> import hashlib
>>> hashlib.sha256(b"hello").hexdigest()[:12]
'2cf24dba5fb0'
>>> hashlib.sha256(b"hello ").hexdigest()[:12]
'5e3235a8346e'
```
