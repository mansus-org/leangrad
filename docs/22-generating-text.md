# 22. Generating text

**Read:** `python/src/leangrad/infer.py`, then `gpu/kernels/decode_block.comp`,
then `python/examples/generate.py`.
**Run:** `cd python && uv run examples/generate.py` (after chapter 20's
`examples/transformer.py` has saved a model).

Chapter 20's model can already write, by rerunning its whole 128-character
window for every new character, and the measurements at the end of this chapter
put that at 987 tokens per second (its tokens are characters). This chapter
takes the same model to 6,355 tokens per second, and on the way meets the limits
that decide how fast any model can write. To generate text, a model **decodes**
autoregressively: it reads the text so far, produces probabilities for the next
token, **samples** one, appends it, and goes round again.

To pick the token, a decoder can take the most likely one every time (*greedy*
decoding), which gives repetitive text. *Temperature* (chapter 20) divides the
logits before the softmax; below 1 it sharpens the distribution, and above 1 it
flattens it. *Top-k* and *top-p* keep only the most likely tokens, the k
likeliest or the fewest whose probabilities add up to p, and sample among those.

Rerunning the whole sequence for every new token repeats work, because in a
causal transformer an earlier token's keys and values never change: the causal
mask of chapter 19 lets them depend only on the tokens up to it. A decoder can
keep them in a **KV cache** instead, run only the new token through the model,
and let it attend over the cache. The work per token drops from a whole
sequence's worth to one token's.

## Build it: a cache

Take the attention you wrote in chapter 19 and feed it one token at a time.
Save as `python/mine/cache.py`:

```python
import numpy as np
from attend import attention, softmax

rng = np.random.default_rng(0)
T, d = 6, 8
x = rng.standard_normal((T, d))
Wq, Wk, Wv = (rng.standard_normal((d, d)) for _ in range(3))
full, _ = attention(x, Wq, Wk, Wv)               # all tokens at once, as in training

keys, values = np.empty((0, d)), np.empty((0, d))
for t in range(T):                               # one token at a time, as in generation
    q = x[t] @ Wq
    keys = np.vstack([keys, x[t] @ Wk])          # append this token's row, keep the rest
    values = np.vstack([values, x[t] @ Wv])
    out = softmax(keys @ q / np.sqrt(d)) @ values
    print(f"token {t}: cache {keys.shape}, difference {abs(out - full[t]).max():.1e}")
```

```
$ uv run mine/cache.py
token 0: cache (1, 8), difference 4.4e-16
token 1: cache (2, 8), difference 1.3e-15
token 2: cache (3, 8), difference 8.9e-16
token 3: cache (4, 8), difference 8.9e-16
token 4: cache (5, 8), difference 4.4e-16
token 5: cache (6, 8), difference 1.8e-15
```

The largest difference is 1.8e-15: the cached answers are those of the full
computation, to the last digits of float64. There is no mask, because there is
nothing to hide; the future isn't in the cache yet. Each step computes one
query, one key and one value, however long the text is, while the cache gains
one row per token.

<!-- figure: kvcache | One decoding step with a KV cache. The new token's query is compared with every cached key, the softmax of those scores weights the cached values, and only row t (the new token's key and value) is computed this step. -->

## Build it: better sampling

`sample` in `python/src/leangrad/infer.py` knows about temperature and nothing
else. This version adds top-k, and tries it on a real distribution: which
character follows "th" in the whole of *A Tale of Two Cities*, the novel whose
first sentence chapter 17 counted, with the logarithms of the counts as logits.
Save it as `python/mine/topk.py` (it downloads the book, 0.8 MB, from Project
Gutenberg the first time):

```python
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

def sample(logits, temperature, rng, top_k=None):
    if temperature == 0:
        return int(np.argmax(logits))
    z = logits / temperature
    if top_k is not None:
        kth = np.sort(z)[-top_k]                 # the smallest logit that survives
        z = np.where(z < kth, -np.inf, z)        # e^(-inf) = 0: never chosen
    p = np.exp(z - z.max())
    return int(rng.choice(len(p), p=p / p.sum()))

if __name__ == "__main__":
    URL = "https://www.gutenberg.org/cache/epub/98/pg98.txt"   # A Tale of Two Cities
    data = Path(__file__).with_name("pg98.txt")
    if not data.exists():
        urlretrieve(URL, data)
    book = data.read_text(encoding="utf-8-sig").split("*** START")[1].split("*** END")[0].lower()
    after = Counter(book[i + 2] for i in range(len(book) - 2) if book[i:i + 2] == "th")
    chars = sorted(after, key=after.get, reverse=True)
    logits = np.log([after[c] for c in chars])   # a model of the next character: log counts
    print(f"{sum(after.values()):,} times 'th'; {len(chars)} different characters follow it: {''.join(chars)!r}")
    for temperature, k in ((0, None), (0.5, None), (1.0, None), (2.0, None), (1.0, 2)):
        rng = np.random.default_rng(0)
        share = np.bincount([sample(logits, temperature, rng, k) for _ in range(10000)], minlength=len(chars)) / 10000
        print(f"T={temperature:<4} top_k={k}: " + "  ".join(f"{c!r} {s:.3f}" for c, s in zip(chars[:4], share)) +
              f"  the other {len(chars) - 4}: {share[4:].sum():.3f}")
```

```
$ uv run mine/topk.py
17,816 times 'th'; 29 different characters follow it: 'ea ior\n,.uysfl;d!-’p?é:)qcnwh'
T=0    top_k=None: 'e' 1.000  'a' 0.000  ' ' 0.000  'i' 0.000  the other 25: 0.000
T=0.5  top_k=None: 'e' 0.936  'a' 0.034  ' ' 0.015  'i' 0.011  the other 25: 0.003
T=1.0  top_k=None: 'e' 0.641  'a' 0.126  ' ' 0.089  'i' 0.070  the other 25: 0.075
T=2.0  top_k=None: 'e' 0.303  'a' 0.133  ' ' 0.105  'i' 0.099  the other 25: 0.360
T=1.0  top_k=2: 'e' 0.841  'a' 0.159  ' ' 0.000  'i' 0.000  the other 25: 0.000
```

At temperature 1 the draws reproduce the book itself: "th" is followed by an e
64% of the time. At temperature 2.0, the 25 rarer characters together come up
in 36% of the draws, more often than the e. Temperature moves probability
between tokens but never removes any, and with 248,000 tokens in a vocabulary
the unlikely ones are so many that *together* they come up often; one absurd
token can derail a whole text. Top-k cuts them off, and with k = 2 nothing but
e and a is ever drawn.
Once it works, move the two new lines into `infer.py`, and give `generate` a
`top_k` to pass on.

To see what greedy decoding does, have chapter 17's bigram table write 60 characters once greedily and three times by sampling; save it as `python/mine/greedy.py`:

```python
import numpy as np

text = "the tape is data and the data is on the tape and the tape is read in reverse "
alphabet = sorted(set(text))
ids = np.array([alphabet.index(c) for c in text])
counts = np.zeros((len(alphabet), len(alphabet)))
for a, b in zip(ids, ids[1:]):
    counts[a, b] += 1
p = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)   # the bigram table of chapter 17

def write(pick, length=60):
    out = [alphabet.index("t")]
    while len(out) < length:
        out.append(pick(p[out[-1]]))
    return "".join(alphabet[i] for i in out)

rng = np.random.default_rng(0)
print("greedy: ", repr(write(np.argmax)))
for _ in range(3):
    print("sampled:", repr(write(lambda row: rng.choice(len(row), p=row))))
```

```
$ uv run mine/greedy.py
greedy:  'tape tape tape tape tape tape tape tape tape tape tape tape '
sampled: 'the atheapea tapere in the the ta tan the is is rers tan is '
sampled: 'tan ape dan rs tandatape tapeveatherse the datapeveape apeve'
sampled: 'the is ind d reape the rere tatatan tape tan ond ise is dath'
```

The likeliest character after `t` is `a`, after `a` it is `p`, and so on round to `t` again, so greedy decoding writes `tape` for as long as you let it. Sampling doesn't loop, but this is a bigram model sampling, and it wanders (`tan ape dan rs`). Temperature and top-k decide where between the two a decoder sits.

## The cost of a token

Decoding does little arithmetic per token and is slow all the same, because by
chapter 8's roofline it is limited by *memory*. One token's work is one row
through every weight matrix: each weight is read once, and used for one
multiplication and one addition. In training, by contrast, each weight, once
read, serves thousands of tokens. For decoding, that gives a rule of thumb:

    tokens per second  ≤  bandwidth / size of the weights

A model of 8 billion parameters at 4.5 bits each (a quantized format, explained
in *Making weights smaller*) is 4.5 GB. With 200 GB/s of bandwidth, it can't
write more than 44 tokens per second, whatever arithmetic hardware sits next to
the memory.

Reading the prompt is another matter. All its tokens are known, so they go
through together, as in training, and each weight read serves all of them. The
two phases have their own names and their own limits:

| | **prefill** (read the prompt) | **decode** (write the answer) |
|---|---|---|
| tokens at a time | all | one |
| limited by | arithmetic | bandwidth |
| 1,000 tokens, 8B model | 16 TFLOP: 0.8 s at 20 TFLOP/s | 22.5 s at 44 tokens/s |
| what you notice | the wait for the first word | the speed of the writing |

If decoding leaves the arithmetic idle, give it more to do per read.
**Batching** decodes many requests at once, so that they share each read of the
weights, and sixteen requests take hardly longer than one. The batch can grow
until the arithmetic becomes the limit: in this example, 20 TFLOP/s divided by
16 GFLOP per token is 1,250 tokens per second, or 28 requests at full speed.
(Each request also reads its own cache, so in practice the number is smaller.)

To work out this section's numbers, and what batching does to them, save it as `python/mine/decodecost.py`:

```python
params, bits = 8e9, 4.5
weights = params * bits / 8                      # bytes to read for every token
bandwidth, flops = 200e9, 20e12                  # bytes per second, FLOP per second
per_token = 2 * params                           # one multiply and one add per weight

def rate(batch):
    """Tokens per second in all, for this many requests decoded together."""
    return min(batch * bandwidth / weights, flops / per_token)

if __name__ == "__main__":
    print(f"weights: {weights / 1e9:.1f} GB; one request writes at most {bandwidth / weights:.0f} tokens/s")
    print(f"1,000 tokens read as a prompt: {1000 * per_token / 1e12:.0f} TFLOP, {1000 * per_token / flops:.1f} s")
    print(f"1,000 tokens written:          {1000 * weights / bandwidth:.1f} s")
    print("requests decoded together   tokens/s in all   tokens/s for each")
    for batch in (1, 4, 16, 28, 64):
        print(f"{batch:25}{rate(batch):16.0f}{rate(batch) / batch:19.1f}")
```

```
$ uv run mine/decodecost.py
weights: 4.5 GB; one request writes at most 44 tokens/s
1,000 tokens read as a prompt: 16 TFLOP, 0.8 s
1,000 tokens written:          22.5 s
requests decoded together   tokens/s in all   tokens/s for each
                        1              44               44.4
                        4             178               44.4
                       16             711               44.4
                       28            1244               44.4
                       64            1250               19.5
```

The first three lines are the numbers above: 44 tokens per second, 0.8 s to read the prompt, 22.5 s to write the answer. In the table, the speed of each request holds at 44.4 up to 28 requests, because they share every read of the weights, so the total grows in proportion. Past 28 the arithmetic is the limit, and 64 requests share 1,250 tokens per second, 19.5 each.

<!-- figure: c22-batching | Tokens per second for a batch of requests, in all and for each, with the 8B model of the text. The total rises with the batch until the arithmetic is the limit; each request keeps its speed until then. -->

Requests don't start and end together, though. Suppose fifteen requests in a
batch of sixteen finish after 50 tokens and the last one runs to 1,000: a server
that waits for the whole batch to finish keeps fifteen places empty for 950
steps. So serving systems rebuild the batch after *every token*, letting
finished requests leave and new ones enter (**continuous batching**). A
newcomer's long prefill would make everyone else stutter, so it is cut into
pieces that run along with the others' decoding (chunked prefill). And because
nobody knows how long an answer will get, the cache is handed out in pages as
the answer grows, the way an operating system hands out memory, instead of
being reserved in advance.

To count what the two schedules cost, serve 200 requests, nine in ten of them 50 tokens long and the rest 1,000, in 16 places; save it as `python/mine/batching.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
lengths = np.where(rng.random(200) < 0.9, 50, 1000)   # most answers are short, some are long
SLOTS = 16

def static():
    """Wait for the whole batch of 16 to finish before starting the next."""
    return sum(lengths[i:i + SLOTS].max() for i in range(0, len(lengths), SLOTS))

def continuous():
    """After every token, finished requests leave and waiting ones take their places."""
    waiting, running, steps = list(lengths), [], 0
    while waiting or running:
        while waiting and len(running) < SLOTS:
            running.append(waiting.pop(0))
        running = [left - 1 for left in running if left > 1]
        steps += 1
    return steps

work = lengths.sum()
for name, steps in (("static", static()), ("continuous", continuous())):
    print(f"{name:10} {steps:6,} steps, {work / (steps * SLOTS):4.0%} of the places used")
```

```
$ uv run mine/batching.py
static     12,050 steps,  20% of the places used
continuous  2,850 steps,  84% of the places used
```

Both schedules produce the same tokens, and this counts steps, not seconds. Waiting for the slowest request of every batch takes 12,050 steps and fills a fifth of the places; refilling after every token takes 2,850 and fills 84%.

A model as small as ours hits neither limit. It is held up by dispatches, and
by the waits between dependent steps.

## Three ways to generate

Without a cache, each new token means running the training model's forward
pass on the whole window and reading the last row's logits, so every step
repeats all of the previous step's work. With a KV cache (one per block, as
above), the work per token is one token's worth, and that is so little that
dispatches and barriers dominate. The third decoder therefore fuses:
`decode_block.comp` runs a whole block for one token in one dispatch, which
brings a token down to five dispatches in all for our two blocks (the
embedding, one `decode_block` per block, a final RMSNorm, and the output
matrix).

## Engineering details worth copying

A few details of `infer.py` and the runtime are small enough to miss and worth
stealing:

- The decoder records its program once and replays it for every token. The
  position changes every step, but push constants are baked into the
  recording, so the position lives in a one-float buffer that the host writes
  before each replay.
- The training model has separate per-head matrices. `pack_layer` lays out one
  block's weights as [Wq | Wk | Wv | Wo | W1 | W3 | W2], with the heads side by
  side, which is the layout the kernel indexes.
- The cache written in one run must be visible to the next run's kernels. The
  runtime's end-of-run barrier makes shader writes visible to later shader
  reads as well as to the host (`tvk_program_run`).
- Before timing anything, `generate.py` decodes a sequence token by token and
  checks every step's logits against the training tape's.

## Parallelism inside a fused kernel

Fusion removes dispatches, and it is tempting to stop there. But a fused kernel
like this one runs as a single workgroup, and a workgroup runs on one of the
GPU's 40 compute units, so whatever its threads do one after another is pure
latency, and the other 39 units can't help. Inside the kernel, the work must
still be spread over the threads it has.

The first version of `decode_block.comp` didn't spread it. It gave each output
column to one thread, which walked its whole dot product alone (64 or 128
multiply-adds in a row), and attention's weighted sum used only 16 threads. The
current kernel keeps 256 threads busy: every matrix-vector product splits each
output column across several threads (`partialDot`) and adds their partial sums
in shared memory (`columnTotal`), and the weighted sum splits the positions the
same way. The maths is the same as before. What changed is how many threads
share it, and the block now does its work in about 53 µs (see *Results*).

## Results

`uv run examples/generate.py`, the tiny model (2 blocks, d = 64), median of
four runs:

| decoder | tokens/s |
|---|---:|
| no cache: rerun the 128-token window for every token | 987 |
| KV cache + one fused `decode_block` per block | 6,355 (6.4×) |

Across the four runs the speedup ranged from 6.3× to 6.7×. The decoder's
logits match the training tape's to 3.6e-6 (relative), over 128 positions.

Where a token's time goes (`uv run bench/decode.py`, median of five runs):

| what | µs |
|---|---:|
| any run of a recorded program: submit, then wait on the fence | 18 |
| one `decode_block` at position 127, without that overhead | about 53 |
| the decoder's whole program per token, at position 0 / 127 / 255 | 113 / 124 / 132 |

About a seventh of each token (the 18 µs) is fixed overhead, and the rest is the
two fused blocks. From position 0 to position 255 the whole program grows by
only 19 µs, which is attention reading a longer cache. `generate.py` takes
157 µs per token (6,355 tokens per second), and the remainder is Python choosing
the next token and writing it in. At this size, a bigger win than faster
kernels would be generating many sequences per run (batching, exercise 3).

## Making weights smaller

A small model is held up by dispatches; a large one, as *The cost of a token*
showed, by reading its weights once per token. The way out is to have fewer
bytes to read, either because each weight is smaller or because each token
reads fewer of them.

**Quantization** stores each weight in fewer bits, so the model decodes faster
and a bigger one fits in the same memory. **GGUF**, llama.cpp's file format,
stores weights in blocks of, say, 32 numbers that share a scale. In Q4_K each
number keeps 4 bits, which comes to 4.5 bits per weight with the scales. Files
mix types: the teacher in chapter 26 keeps some tensors at higher precision, so
its 35 billion parameters take 22.1 GB, about 5 bits each. How a weight becomes
a small integer and a scale, and what the rounding costs in accuracy, is the
subject of chapter 30.

**Mixture of experts (MoE)** reads fewer weights instead of smaller ones. That
teacher is "35B-A3B": each block has 256 feed-forward "experts", and a small
router picks 8 per token (plus one shared expert that every token uses). All 35B
weights must sit in memory, but each token uses only about 3B, so its arithmetic
per token is that of a 3B model while what it knows is that of a much bigger
one. Chapter 24 builds the router.

## Fill in the code

Choosing the next token, as `mine/topk.py` does: greedy at temperature 0;
otherwise a draw from the softmax of logits divided by the temperature,
among the top k only if k is given. The checks draw many times with a fixed
seed and count.

```python exercise=topk file=mine/ex_topk.py
import numpy as np

def sample(logits, temperature, rng, top_k=None):
    """One token: the most likely at temperature 0; else drawn from
    softmax(logits / temperature), among the top_k most likely if top_k is given."""
    if temperature == 0:
        return ___
    z = ___
    if top_k is not None:
        kth = ___                             # the smallest logit that survives
        z = np.where(z < kth, -np.inf, z)     # e^(-inf) = 0: never chosen
    p = np.exp(z - z.max())
    return int(rng.choice(len(p), p=p / p.sum()))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    print([sample(logits, 1.0, rng) for _ in range(20)])
```

```python check=topk
import numpy as np
from ex_topk import sample

logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))

def draws(temperature, top_k=None, n=20000):
    rng = np.random.default_rng(0)
    return np.bincount([sample(logits, temperature, rng, top_k) for _ in range(n)], minlength=4) / n

def test_temperature_0_is_greedy():
    rng = np.random.default_rng(0)
    assert all(sample(logits[::-1], 0, rng) == 3 for _ in range(10))

def test_temperature_1_draws_by_the_probabilities():
    assert np.allclose(draws(1.0), [0.5, 0.3, 0.15, 0.05], atol=0.015)

def test_a_low_temperature_sharpens():
    assert draws(0.25)[0] > 0.85

def test_top_k_keeps_only_the_k_most_likely():
    share = draws(1.0, top_k=2)
    assert share[2] == share[3] == 0 and np.isclose(share[0], 0.5 / 0.8, atol=0.015)
```

```python solution=topk
import numpy as np

def sample(logits, temperature, rng, top_k=None):
    """One token: the most likely at temperature 0; else drawn from
    softmax(logits / temperature), among the top_k most likely if top_k is given."""
    if temperature == 0:
        return int(np.argmax(logits))
    z = logits / temperature
    if top_k is not None:
        kth = np.sort(z)[-top_k]              # the smallest logit that survives
        z = np.where(z < kth, -np.inf, z)     # e^(-inf) = 0: never chosen
    p = np.exp(z - z.max())
    return int(rng.choice(len(p), p=p / p.sum()))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    print([sample(logits, 1.0, rng) for _ in range(20)])
```

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-22).

- **P1.** The next token has probabilities 0.5, 0.2, 0.15, 0.1 and 0.05. Which
  tokens does top-k keep with k = 2, and top-p with p = 0.8? What are the
  probabilities afterwards?
- **P2.** A model has 24 blocks, and each token leaves a key and a value of 1,024
  fp16 numbers in each block. How large is the cache after 4,096 tokens?
- **P3.** Weights are stored in blocks of 32: 4 bits each, plus one fp16 scale per
  block. How many bits is that per weight? How large is a model of 8 billion?
- **P4.** A model of 70 billion parameters at 4 bits runs on a machine with 100 GB/s
  of bandwidth. How fast can it write? What does a GPU with twice the FLOP/s
  change, for writing and for reading the prompt?
- **I1.** The logits are (2, 1, 0). Compute the probabilities at temperatures 0.5, 1
  and 2. What do they become as the temperature approaches 0?

## Exercises

1. Build the unfused decoder: the same steps as separate dispatches
   (rmsnorm, matmul, rope, a cache-write kernel, an attention kernel, ...).
   Measure where it lands between "no cache" and "fused". Where do its
   microseconds go?
2. Prefill with the training kernels: run the whole prompt through the
   training tape once, and copy its k and v rows into the cache, instead of
   feeding the prompt one token at a time.
3. Batch: decode B sequences at once (caches B × as large, one dispatch per
   block for all B). How do tokens/s per sequence and in total change?
4. Quantize: store the packed weights as 8-bit integers with a scale per row
   and dequantize inside `decode_block`. Measure size, speed, and the change
   in the logits.
5. Implement top-p: keep the smallest set of tokens whose probabilities add up
   to at least p. When does it behave differently from top-k?

## Further reading

- Holtzman, Buys, Du, Forbes and Choi, "The curious case of neural text degeneration", ICLR 2020. Why greedy text repeats itself, and top-p sampling. <https://arxiv.org/abs/1904.09751>
- Fan, Lewis and Dauphin, "Hierarchical neural story generation", ACL 2018. Top-k sampling. <https://arxiv.org/abs/1805.04833>
- Pope et al., "Efficiently scaling transformer inference", MLSys 2023. The KV cache and why decoding is memory-bound. <https://arxiv.org/abs/2211.05102>
- Kwon et al., "Efficient memory management for large language model serving with PagedAttention", SOSP 2023. vLLM, batching and paged caches. <https://arxiv.org/abs/2309.06180>
- Shazeer et al., "Outrageously large neural networks: the sparsely-gated mixture-of-experts layer", ICLR 2017. <https://arxiv.org/abs/1701.06538>
- Fedus, Zoph and Shazeer, "Switch transformers: scaling to trillion parameter models with simple and efficient sparsity", *JMLR* 23, 2022. <https://arxiv.org/abs/2101.03961>
- ggml, the GGUF file format specification. <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
- Hugging Face, "GGUF": the quantization types and their bits per weight. <https://huggingface.co/docs/hub/gguf>
- llama.cpp. <https://github.com/ggml-org/llama.cpp>
- Agrawal et al., "SARATHI: efficient LLM inference by piggybacking decodes with chunked prefills", 2023. <https://arxiv.org/abs/2308.16369>
