# 22. Generating text

**Read:** `python/src/leangrad/infer.py`, then `gpu/kernels/decode_block.comp`,
then `python/examples/generate.py`.
**Run:** `cd python && uv run examples/generate.py` (after chapter 20's
`examples/transformer.py` has saved a model).

Chapter 20's model could already write, slowly, by rerunning its whole window
for every new character. This chapter makes it write fast, and on the way meets
the limits that decide how fast any model can write. To generate text, a model
**decodes** autoregressively: it reads the text so far, produces probabilities
for the next token, **samples** one, appends it, and goes round again.

**Sampling.** There is more than one way to pick the token:
- *Greedy* (always the most likely token) is repetitive.
- *Temperature* (chapter 20) divides the logits before softmax: below 1 it
  sharpens the distribution, above 1 it flattens it.
- *Top-k* and *top-p* keep only the most likely tokens: the k likeliest, or the
  fewest whose probabilities add up to p.

**The KV cache.** In a causal transformer, an earlier token's keys and values
never change, because the causal mask of chapter 19 lets them depend only on the
tokens up to it. So instead of rerunning the whole sequence for each new token,
keep them in a cache, and process only the new token, attending over the cache.
The work per token drops from a whole sequence's worth to one token's.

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

The answers are those of the full computation, to the last digits of float64.
There is no mask, because there is nothing to hide: the future isn't in the
cache yet. And each step computes one query, one key and one value, however long
the text is.

<!-- figure: kvcache | One decoding step with a KV cache. The new token's query is compared with every cached key, the softmax of those scores weights the cached values, and only row t (the new token's key and value) is computed this step. -->

## Build it: better sampling

`sample` in `python/src/leangrad/infer.py` knows about temperature and nothing
else, so let's give it top-k. Save as `python/mine/topk.py`:

```python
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
    logits = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
    for temperature, k in ((0, None), (0.5, None), (1.0, None), (2.0, None), (1.0, 2)):
        rng = np.random.default_rng(0)
        draws = [sample(logits, temperature, rng, k) for _ in range(10000)]
        print(f"T={temperature:<4} top_k={k}: ", np.bincount(draws, minlength=5) / 10000)
```

```
$ uv run mine/topk.py
T=0    top_k=None:  [1. 0. 0. 0. 0.]
T=0.5  top_k=None:  [8.682e-01 1.137e-01 1.530e-02 2.300e-03 5.000e-04]
T=1.0  top_k=None:  [0.633  0.2415 0.0819 0.0311 0.0125]
T=2.0  top_k=None:  [0.429  0.2597 0.1607 0.0925 0.0581]
T=1.0  top_k=2:  [0.7325 0.2675 0.     0.     0.    ]
```

Temperature moves probability between tokens but never removes any. With
248,000 tokens in a vocabulary, the unlikely ones are so many that *together*
they come up often, and one absurd token can derail a whole text. Top-k cuts
them off. Once it works, move the two new lines into `infer.py`, and give
`generate` a `top_k` to pass on.

## What a token costs

Why is writing slow at all, when the arithmetic per token is so small? One
token's work is one row through every weight matrix: each weight is read once,
and used for one multiplication and one addition. In training, by contrast, each
weight, once read, serves thousands of tokens. So by chapter 8's roofline,
generating is limited by *memory*, which gives a rule of thumb:

    tokens per second  ≤  bandwidth / size of the weights

A model of 8 billion parameters at 4.5 bits each (a quantized format; the last
section of this chapter explains it) is 4.5 GB. With 200 GB/s of bandwidth, it
can't write more than 44 tokens per second, whatever arithmetic hardware sits
next to the memory.

Reading the prompt is another matter. All its tokens are known, so they go
through together, as in training. The two phases have names, and different
limits:

| | **prefill** (read the prompt) | **decode** (write the answer) |
|---|---|---|
| tokens at a time | all | one |
| limited by | arithmetic | bandwidth |
| 1,000 tokens, 8B model | 16 TFLOP: 0.8 s at 20 TFLOP/s | 22.5 s at 44 tokens/s |
| what you notice | the wait for the first word | the speed of the writing |

If decoding leaves the arithmetic idle, give it more to do per read. **Batching** decodes
many requests at once and shares each read of the weights. Sixteen requests take
hardly longer than one, until the arithmetic becomes the limit: in this example
20 TFLOP/s divided by 16 GFLOP per token is 1,250 tokens per second, or 28
requests at full speed. (Each request also reads its own cache, so in practice
it is fewer.)

Requests don't start and end together, though, and a server that waits for the
whole batch to finish leaves the short ones' places empty, like a bus that
won't pick anyone up until its last passenger has got off. So serving systems
rebuild the batch after *every token*: finished requests leave, new ones enter
(**continuous batching**). A newcomer's long prefill would make everyone else
stutter, so it is cut into pieces that run along with the others' decoding. And
because nobody knows how long an answer will get, the cache isn't reserved in
advance but handed out in pages, like an operating system's memory.

For a model as small as ours, neither limit is the one that bites. The third
one does: launches, and the waits between dependent steps, which is what the
next section is about.

## Three ways to generate

1. **No cache.** For each new token, run the training model's forward pass on
   the whole window and read the last row's logits. Simple, and each step
   repeats all the previous step's work.
2. **KV cache**, as above, with one cache per layer. The work per token is one
   token's worth.
3. **KV cache + fused blocks.** One token's work is tiny, so launches and
   barriers dominate. `decode_block.comp` runs a whole block for one token in
   one dispatch: five dispatches per token in all for our two blocks (the
   embedding, one `decode_block` per block, a final RMSNorm, and the output
   matrix).

## Engineering details worth copying

A few details of `infer.py` and the runtime are small enough to miss and useful
enough to steal:

- **Record once, replay per token.** The position changes every step, but
  push constants are baked into the recording. So the position lives in a
  one-float buffer that the host writes before each replay.
- **Weight packing.** The training model has separate per-head matrices.
  `pack_layer` lays out one block's weights as [Wq | Wk | Wv | Wo | W1 | W3 |
  W2], with the heads side by side, which is the layout the kernel indexes.
- **Visibility across runs.** The cache written in one run must be visible
  to the next run's kernels. The runtime's end-of-run barrier makes shader
  writes visible to later shader reads as well as to the host
  (`tvk_program_run`).
- **Correctness first.** `generate.py` decodes a sequence token by token and
  checks every step's logits against the training tape's, before timing
  anything.

## The first fused kernel was slow (and why)

Fusion removes launches, and it is tempting to stop there. But a fused kernel
like this one runs as a single workgroup, and a workgroup runs on one of the
GPU's 40 compute units, so whatever its threads do one after another is pure
latency, and the other 39 units can't help. **The fused kernel must still use
the parallelism it has.**

The kernel's own history makes the point. Its first version gave each output
column to one thread, which walked its whole dot product alone (64 or 128
multiply-adds in a row), and attention's weighted sum used only 16 threads. The
current kernel keeps 256 threads busy. Every matrix-vector product splits each
output column across several threads (`partialDot`) and adds their partial sums
in shared memory (`columnTotal`), and the weighted sum splits the positions the
same way. The maths hasn't changed at all; what changed is how many threads
share it, and the block now does its work in about 53 µs (results below).

## Results

`uv run examples/generate.py`, the tiny model (2 blocks, d = 64), median of
four runs:

| decoder | tokens/s |
|---|---:|
| no cache: rerun the 128-token window for every token | 987 |
| KV cache + one fused `decode_block` per layer | 6,355 (6.4×) |

Across the four runs the speedup ranged from 6.3× to 6.7×. The decoder's
logits match the training tape's to 3.6e-6 (relative), over 128 positions.

Where a token's time goes (`uv run bench/decode.py`, median of five runs):

| what | µs |
|---|---:|
| any run of a recorded program: submit, then wait on the fence | 18 |
| one `decode_block` at position 127, without that overhead | about 53 |
| the decoder's whole program per token, at position 0 / 127 / 255 | 113 / 124 / 132 |

So about a seventh of each token is fixed overhead, the rest is the two fused
blocks, and attention grows slowly with the position. The remainder of
`generate.py`'s 157 µs per token is Python choosing the next token and writing
it in. At this size, a bigger win than faster kernels would be generating many
sequences per run (batching, exercise 3).

## Making weights smaller

A small model is held up by launches; a large one, as "What a token costs"
showed, by reading its weights, once per token. The way out is to have fewer
bytes to read, and there are two ways to get there. This section only points
at them.

**Quantization** stores each weight in fewer bits, so the model decodes faster
and a bigger one fits in the same memory. **GGUF**, llama.cpp's file format,
stores weights in blocks of, say, 32 numbers that share a scale. In Q4_K each
number keeps 4 bits, which comes to 4.5 bits per weight with the scales. Files
mix types: the teacher in chapter 27 keeps some tensors at higher precision, so
its 35 billion parameters take 22.1 GB, about 5 bits each. How a weight becomes
a small integer and a scale, and what the rounding costs in accuracy, is the
subject of chapter 30.

**Mixture of experts (MoE)** reads fewer weights instead of smaller ones. That
teacher is "35B-A3B": each layer has 256 feed-forward "experts", and a small
router picks 8 per token (plus one shared expert that every token uses). All 35B
weights must sit in memory, but each token uses only about 3B, so it computes
like a 3B model and knows like a much bigger one. Chapter 24 builds the router.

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
   Measure it between "no cache" and "fused". Where do its microseconds go?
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
