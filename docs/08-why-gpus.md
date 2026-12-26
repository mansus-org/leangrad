# 8. GPUs and the roofline

A CPU core runs one stream of instructions very fast, with big caches and
clever prediction so that each instruction waits as little as possible, which
is ideal for branchy, sequential code. A **GPU** makes the opposite trade. It
has thousands of simple lanes that run the same instruction on different data,
and when they have to wait for memory, the GPU switches to other work where a
CPU would try to predict its way out. That trade suits the same arithmetic on
millions of numbers, which is exactly what model training is.

Two numbers describe any machine for this kind of work. **Memory bandwidth** is
how many bytes per second can move between memory and the processor. The
machine I measured this book on has a Radeon 8060S, which shares 256-bit
LPDDR5X-8000 memory with the CPU: 256 GB/s on paper, about 200 GB/s in
practice. **Peak compute** is how many floating-point operations per second
(FLOP/s) the processor can do. The 8060S has 40 compute units (2,560 lanes) at
up to 2.9 GHz, good for 14.8 TFLOP/s (10¹² FLOP/s) in float32 if you count a
fused multiply-add (a·b + c in one instruction) as two operations, or 29.7 on
paper when RDNA 3's dual issue pairs every instruction. 16-bit matrix
instructions go further (chapter 16).

Their ratio tells you which of them sets the speed of a given kernel. A kernel
that does few operations per byte it reads (it has a low **arithmetic
intensity**, to use the figure's term) is **memory-bound**: it finishes when
the bytes have arrived, and faster arithmetic wouldn't help at all. One that
does many is **compute-bound**. The crossover, where moving the bytes and doing
the arithmetic take the same time, is peak compute divided by bandwidth: on
this machine, between about 60 and 120 FLOP per byte (the two ends come from
the two peak figures above, both divided by the bandwidth on paper). Chapters
15 and 16 take one of each: the perceptron, at 0.5 FLOP/byte and memory-bound,
and the matrix product, at up to hundreds of FLOP/byte and compute-bound.

All of this fits in one line, time ≥ max(bytes / bandwidth, FLOPs / peak), and
the picture it draws is called the **roofline**. The name comes from the same
line turned into a limit on speed, which you get by dividing the operations by
the time: FLOP/s ≤ min(peak, bandwidth × FLOP per byte). Plotted against FLOP
per byte, memory gives a rising diagonal and compute a flat ceiling, and the
two meet at the crossover in the outline of a roof.

<!-- figure: roofline | The roofline of this machine with five measured kernels (log scales). Kernels near the diagonal are limited by memory bandwidth. Fusing the perceptron step halved its bytes, which moved it right and up. The matrix products sit far from the diagonal: their limit is the arithmetic and how well the kernel organizes it. PyTorch's bfloat16 product uses the matrix cores, a higher ceiling than our float32 kernel can reach (16-bit numbers also halve the bytes, so its point sits further right). -->

## Predict before you measure

The roofline earns its keep on the back of an envelope, before any code
exists. Take the two workloads of this part, at the sizes I benchmark later:

| | perceptron step | matrix product |
|---|---|---|
| size | X is 131,072 × 1,024, float32 | n = 4,096, float32 |
| bytes that must move | X twice: 1.07 GB | A, B and C once: 0.20 GB |
| time to move them at 200 GB/s | **5.4 ms** | 1.0 ms |
| operations | 0.54 GFLOP | 137 GFLOP |
| time to do them at 14.8 TFLOP/s | 0.04 ms | **9.3 ms** |

A step can't take less than the larger of its two times. For the perceptron
the larger is memory, by a factor of 150, so arithmetic for free would leave it
no faster. My perceptron step, with one kernel per node, takes 5.60 ms, already
close to that limit, and the only way to go faster is to change what it reads,
which is what chapter 15 does. The matrix product is limited by arithmetic
instead, *if* each number is loaded only once, and that is a large if: the
first version I write is far from it, and chapter 16 is about getting closer.

The two divisions in that table can be done for any kernel whose bytes and
operations you can count. Save this as `python/mine/bounds.py`:

```python
bandwidth, peak = 200e9, 14.8e12             # this machine: bytes per second in practice, FLOP/s at peak

def matmul(n):
    return 12 * n * n, 2 * n**3              # A, B and C once, in float32

kernels = {
    "sum of 10^8 floats": (4e8, 1e8),
    "[8192, 8192] matrix times vector": (4 * 8192**2, 2 * 8192**2),
    "matrix product, n = 64": matmul(64),
    "matrix product, n = 512": matmul(512),
    "matrix product, n = 4096": matmul(4096),
}

if __name__ == "__main__":
    print(f"crossover at {peak / bandwidth:.0f} FLOP per byte")
    print(f"{'kernel':34} {'FLOP/byte':>9} {'memory us':>10} {'compute us':>10}  limit")
    for name, (moved, flops) in kernels.items():
        memory, compute = moved / bandwidth, flops / peak
        print(f"{name:34} {flops / moved:9.2f} {memory * 1e6:10.2f} {compute * 1e6:10.2f}  {'memory' if memory > compute else 'compute'}")
```

```
$ uv run mine/bounds.py
crossover at 74 FLOP per byte
kernel                             FLOP/byte  memory us compute us  limit
sum of 10^8 floats                      0.25    2000.00       6.76  memory
[8192, 8192] matrix times vector        0.50    1342.18       9.07  memory
matrix product, n = 64                 10.67       0.25       0.04  memory
matrix product, n = 512                85.33      15.73      18.14  compute
matrix product, n = 4096              682.67    1006.63    9286.42  compute
```

The sum and the matrix-vector product do one or two operations per number they
read, so memory sets their time, 300 and 150 times over what the arithmetic
needs. The matrix product changes sides as it grows, because it does n³
operations on n² numbers: at n = 64 the bytes take 6 times longer than the
arithmetic, at n = 512 the two are within 20% of each other (the crossover is 74
FLOP per byte and this product is at 85), and at n = 4,096 the arithmetic takes
9 times longer.

LLM decoding (generating text one token at a time) is memory-bound like the
perceptron: every weight is read once per token, for one multiply-add. So is
most of training's work outside matrix products (norms, activations,
optimizers). Matrix products, called **GEMMs** (general matrix-matrix
multiplications), are the main compute-bound exception, and chapter 16 is
theirs.

## Latency, bandwidth and cache lines

Bandwidth says how many bytes arrive per second once they flow. **Latency** says
how long you wait for the first one: typically around 100 ns for main memory.
The two are as different as the width of a road and its length, and here it's
the length that hurts, because in 100 ns a core at 5 GHz could have done 500
cycles of work.

Suppose you asked for 4 bytes, waited for them, and only then asked for the
next 4. You would get 4 bytes per 100 ns, which is 0.04 GB/s, thousands of
times less than the hardware can do.

Machines close the gap by fetching more per request and by keeping many
requests in flight at once. Memory moves in blocks called **cache lines**, 64
bytes on a CPU and often 128 on a GPU, so when you read one float, its
neighbours come along whether you wanted them or not. Keeping many requests in
flight is the deepest reason a GPU has thousands of threads: while some
compute, enough others are waiting for data to keep the memory busy (chapter 9
works out how many is enough).

You can see cache lines from Python, through every layer of software that sits
between a NumPy call and the memory. Add up every k-th number of a long array;
save this as `python/mine/stride.py`:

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

(Yours will differ, and vary from run to run.) Going from k = 1 to k = 16 does
16 times less arithmetic, and the time falls by only a third, from 37 ms to
25 ms. The cause is the line size: 16 floats are 64 bytes, one cache line, so
up to k = 16 every line is still read in full. Past 16, skipping saves whole
lines, and the time finally drops (8 ms at k = 64). The machine charges you for
the lines you touch, however few of their numbers you use, and that is why the
order in which a kernel reads a matrix matters so much (chapters 10 and 16).

The timings above belong to one machine and vary from run to run, but their
cause can be counted. A float is 4 bytes and a line is 64, so an array that
starts at a line boundary has floats 0 to 15 in line 0, 16 to 31 in line 1, and
so on. This program counts the lines that the same additions read. Save it as
`python/mine/lines.py`:

```python
import numpy as np

line, n = 64, 2**20                          # bytes in a cache line; floats in x

def lines_read(k):
    """Cache lines touched when adding every k-th float of x."""
    address = np.arange(0, n, k) * 4
    return np.unique(address // line).size

if __name__ == "__main__":
    print("every k-th number   numbers added   lines read   bytes moved per byte used")
    for k in (1, 2, 4, 8, 16, 32, 64):
        added = len(range(0, n, k))
        print(f"{k:17d}   {added:13,d}   {lines_read(k):10,d}   {lines_read(k) * line / (added * 4):25.1f}")
```

```
$ uv run mine/lines.py
every k-th number   numbers added   lines read   bytes moved per byte used
                1       1,048,576       65,536                         1.0
                2         524,288       65,536                         2.0
                4         262,144       65,536                         4.0
                8         131,072       65,536                         8.0
               16          65,536       65,536                        16.0
               32          32,768       32,768                        16.0
               64          16,384       16,384                        16.0
```

<!-- figure: c08-lines | Skipping through an array of 2²⁰ floats, as a share of what k = 1 reads. The numbers added (hollow) fall with k, but the lines read (solid) stay where they are until k = 16, the number of floats in a line, and only then follow. -->

Nothing is timed, so every machine prints the same. Up to k = 16 every line
still holds a number you add: the numbers added fall 16 times, the lines read
not at all, and each byte you use costs up to 16 bytes moved. Past 16 whole
lines are skipped and the count falls again, which is the shape of the time
column in `stride.py`.

## The memory wall

For decades, peak FLOP/s has grown much faster than bandwidth, and the gap has
earned a name, the *memory wall*. Shrinking transistors made arithmetic units
smaller, faster and more numerous, but did much less for the wires that leave
the chip: only so many fit along its edge, and the board sets how long they
are.

Energy per operation points the same way. Horowitz (2014) gives these figures
for a 45 nm chip:

| operation on 32 bits | energy |
|---|---:|
| add two floats | 0.9 pJ |
| multiply two floats | 3.7 pJ |
| read from on-chip SRAM (small cache) | 5 pJ |
| read from off-chip DRAM | 640 pJ |

Newer chips spend less on all four, but the ranking hasn't changed. One number
fetched from DRAM costs as much energy as 170 multiplications, so a chip with a
fixed power budget can't afford to fetch more than a few numbers per hundred
operations. The kernels of this part share one goal: to do as much as possible
with each number they fetch. Fusion does it by merging steps that read the
same data (chapter 15), tiling by reusing data while it is still close at hand
(chapter 16), and quantization, more bluntly, by making each number smaller
(chapter 30).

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
