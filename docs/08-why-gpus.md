# 8. Why GPUs

A CPU core runs one stream of instructions very fast, with big caches and
clever prediction so that each instruction waits as little as possible.
That's ideal for branchy, sequential code. A **GPU** makes the opposite trade.
It has thousands of simple lanes that run the same instruction on different
data, and it hides the wait for memory by switching to other work instead of
predicting. That's ideal for "the same arithmetic on millions of numbers",
which is exactly what model training is.

Two numbers describe any machine for this kind of work:

- **Memory bandwidth**: how many bytes per second can move between memory and
  the processor. The Radeon 8060S in this machine shares 256-bit LPDDR5X-8000
  memory with the CPU: 256 GB/s on paper, about 200 GB/s in practice.
- **Peak compute**: how many floating-point operations per second (FLOP/s).
  The 8060S has 40 compute units (2,560 lanes) at up to 2.9 GHz: 14.8
  TFLOP/s (10¹² FLOP/s) in float32, counting a fused multiply-add as two
  operations, or 29.7 on paper when RDNA 3's dual issue pairs every
  instruction. 16-bit matrix instructions go further (chapter 16).

Their ratio decides everything. A kernel that does few operations per byte
it reads is **memory-bound**: it finishes when the bytes have moved, and
faster arithmetic wouldn't help. One that does many is **compute-bound**. The
crossover here is between about 60 and 120 FLOP per byte. Chapters 15 and 16 are
one of each: the perceptron (0.5 FLOP/byte, memory-bound) and the matrix
product (up to hundreds of FLOP/byte, compute-bound). This picture, time ≥
max(bytes / bandwidth, FLOPs / peak), is called the **roofline**.

<!-- figure: roofline | The roofline of this machine with five measured kernels (log scales). Kernels near the diagonal are limited by memory bandwidth. Fusing the perceptron step halved its bytes, which moved it right and up. The matrix products sit far from the diagonal: their limit is arithmetic, and how well the kernel organizes it. PyTorch's bfloat16 product uses the matrix cores, a higher ceiling than our float32 kernel can reach (16-bit numbers also halve the bytes, so its point sits further right). -->

## Predict before you measure

The roofline is most useful as a calculation on the back of an envelope. Take
the two workloads of this part, at the sizes we benchmark later:

| | perceptron step | matrix product |
|---|---|---|
| size | X is 131072 × 1024, float32 | n = 4096, float32 |
| bytes that must move | X twice: 1.07 GB | A, B and C once: 0.20 GB |
| time to move them at 200 GB/s | **5.4 ms** | 1.0 ms |
| operations | 0.54 GFLOP | 137 GFLOP |
| time to do them at 14.8 TFLOP/s | 0.04 ms | **9.3 ms** |

The step can't take less than the larger of its two times. For the perceptron
that is memory, by a factor of 150: a kernel with free arithmetic would be no
faster. Ours, with one kernel per node, takes 5.60 ms. It is already close to
its limit, and the only way to go faster is to change what it reads, which
is chapter 15. For the matrix product the limit is arithmetic, *if* each
number is loaded only once. The first version we write will be far from that,
and chapter 16 is about getting closer.

LLM decoding is in the same regime: every weight is read once per token. So
is most of training's non-GEMM work (norms, activations, optimizers). GEMMs
are the main compute-bound exception (chapter 16).

## Latency, bandwidth and cache lines

Bandwidth says how many bytes arrive per second once they flow. **Latency** says
how long you wait for the first one, typically around 100 ns for main memory.
They are different things, like the width of a road and its length. In 100 ns a
core at 5 GHz could have done 500 cycles of work.

If you asked for 4 bytes, waited, and asked for the next 4, you would get 4
bytes per 100 ns: 0.04 GB/s, thousands of times less than the hardware can do.
Machines close that gap in two ways:

- **Ask for more at a time.** Memory comes in **cache lines**, 64 bytes on a CPU
  and often 128 on a GPU. Read one float, and its neighbours come along.
- **Have many requests on the way at once.** This is the deepest reason for a GPU's
  thousands of threads: while some compute, enough others are waiting for data to keep
  the memory busy. Chapter 9 works out how many it takes.

You can see cache lines from Python. Add up every k-th number of a long array.
Save as `python/mine/stride.py`:

```python
import time
import numpy as np

x = np.ones(2**28, dtype=np.float32)      # 1 GiB, far more than any cache holds

def best(f, tries=5):
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)

print("every k-th number   numbers added   time")
for k in (1, 2, 4, 8, 16, 32, 64):
    y = x[::k]
    print(f"{k:17d}   {len(y):13,d}   {best(y.sum) * 1e3:5.0f} ms")
```

```
$ uv run mine/stride.py
every k-th number   numbers added   time
                1     268,435,456      37 ms
                2     134,217,728      28 ms
                4      67,108,864      35 ms
                8      33,554,432      27 ms
               16      16,777,216      25 ms
               32       8,388,608      12 ms
               64       4,194,304       8 ms
```

(Yours will differ, and vary from run to run.) From k = 1 to k = 16 there is 16
times less arithmetic, and the time falls by only a third. 16 floats are 64
bytes: up to there, every line is still read in full. After that, skipping saves
whole lines and the time drops. **The machine charges you for the lines you
touch, not for the numbers you use.** That is why it matters in which order a
kernel reads a matrix (chapter 9).

## Why arithmetic is cheap and memory isn't

Making transistors smaller made arithmetic units smaller, faster and more
numerous. It did much less for the wires that leave the chip, whose number is
limited by its edge and whose length is set by the board. So peak FLOP/s has
grown much faster than bandwidth, for decades. The gap has a name, the *memory
wall*.

Energy tells the same story. Horowitz (2014) gives these figures for a 45 nm
chip:

| operation on 32 bits | energy |
|---|---:|
| add two floats | 0.9 pJ |
| multiply two floats | 3.7 pJ |
| read from on-chip SRAM (small cache) | 5 pJ |
| read from off-chip DRAM | 640 pJ |

Newer chips use less for all of them, but the order remains. One number from
DRAM costs as much energy as 170 multiplications. A chip with a fixed power
budget can't afford to fetch more than a few numbers per hundred operations. The
kernels of this part have one goal in common: **do as much as possible with each
number you fetch**. Fusion does it by merging steps that read the same data
(chapter 15), tiling by reusing data while it is close (chapter 16), and
quantization by making each number smaller (chapter 30).

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-8).

- **P1.** An invented machine moves 200 GB/s and computes 2,000 GFLOP/s. A kernel
  reads 400 MB and does 0.2 GFLOP. What is the least time it can take? What if it
  does 8 GFLOP on the same data? At how many FLOP per byte does the limit change?
- **P2.** X has a million rows of 256 float32 numbers. How long does one read
  take at 200 GB/s? And in fp16?
- **I1.** Measure your own memory: make 100 million float32 values with `np.ones`,
  time `x.sum()` with `time.perf_counter()` a few times, and divide the bytes by
  the best time. How far is it from the bandwidth your machine is sold with?

## Exercises

1. Look up the memory bandwidth and the float32 peak of a machine you use.
   Where is its crossover, in FLOP per byte?
2. An 8-billion-parameter model stored in 4 bits per weight is about 4 GB. Every
   weight is read once per generated token. What is the most tokens per second
   it could write at 200 GB/s? Which specification of a GPU would you
   look at first when buying one to run such models?
3. Element-wise `add` on n floats: how many bytes, how many operations? Where
   does it sit on the figure?

## Further reading

- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", *Communications of the ACM* 52(4), 2009. <https://doi.org/10.1145/1498765.1498785>
- AMD, Ryzen AI Max+ 395 specifications: Radeon 8060S, 40 graphics cores at 2,900 MHz, 256-bit LPDDR5x-8000. <https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html>
- AMD ROCm documentation, "System Speed-of-Light" (RDNA): floating-point operations per compute unit per cycle, with and without dual issue. <https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/rdna/system-speed-of-light.html>
- Chips and Cheese, "Strix Halo's Memory Subsystem: Tackling iGPU Challenges", 2025. <https://old.chipsandcheese.com/2025/10/31/37437/>
- Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014. The energy figures. <https://doi.org/10.1109/ISSCC.2014.6757323>
