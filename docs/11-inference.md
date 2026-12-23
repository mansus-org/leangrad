# 11. Inference: generating text fast

**Read:** `python/src/leangrad/infer.py`, then `gpu/kernels/decode_block.comp`,
then `python/examples/generate.py`.
**Run:** `cd python && uv run examples/generate.py` (after lesson 10's
`examples/transformer.py` has saved a model).

## Three ways to generate

1. **No cache.** For each new token, run the training model's forward pass on
   the whole window and read the last row's logits. Simple, and each step
   repeats all the previous step's work.
2. **KV cache.** Earlier tokens' keys and values never change, so keep them.
   Each step computes q, k, v for the new token only, appends k and v to a
   per-layer cache, and attends over the cache. The work per token is one
   token's worth.
3. **KV cache + fused blocks.** One token's work is tiny, so launches and
   barriers dominate. `decode_block.comp` runs a whole block for one token in
   one dispatch: five dispatches per token in all.

## Engineering details worth copying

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

The first `decode_block` gave each output column to one thread, which walked
its whole dot product alone; attention's weighted sum used only 16 threads.
A workgroup runs on one of the GPU's 40 compute units, so long serial loops
inside it are pure latency. The rewrite uses 256 threads.
Every matrix-vector product splits each output column across several threads
(`partialDot`) and adds their partial sums in shared memory (`columnTotal`),
and the weighted sum splits the positions the same way. Same math; the
rewritten block does its work in about 41 µs (results below). **Fusion removes launches, but the fused kernel must
still use the parallelism it has.**

## Results

`uv run examples/generate.py`, the tiny model (2 blocks, d = 64), median of
four runs:

| decoder | tokens/s |
|---|---:|
| no cache: rerun the 128-token window for every token | 1,049 |
| KV cache + one fused `decode_block` per layer | 6,897 (6.6×) |

Across the four runs the speedup ranged from 5.9× to 7.0×. The decoder's
logits match the training tape's to 4.8e-6 (relative), over 128 positions.

Where a token's time goes (`uv run bench/decode.py`):

| what | µs |
|---|---:|
| any run of a recorded program: submit, then wait on the fence | 33 |
| one `decode_block` at position 127, without that overhead | about 41 |
| the decoder's whole program per token, at position 0 / 127 / 255 | 119 / 129 / 138 |

So a quarter of each token is fixed overhead and most of the rest is the two
fused blocks; attention grows slowly with the position. The rest of
`generate.py`'s 145 µs per token is Python choosing the next token and
writing it in. At this size, a bigger win than faster kernels would be
generating many sequences per run (batching, exercise 3).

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
