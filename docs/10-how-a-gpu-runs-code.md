# 10. Threads, subgroups and memory

You write one function, the **kernel**, and launch it over a grid of
**threads** (also called *invocations*). Each thread runs the same code and
uses its index to pick its piece of work, like the body of a loop whose
iterations all run at once:

    // elementwise.comp: thread i computes entry i
    uint i = gl_GlobalInvocationID.x;
    if (i < n) o[i] = a[i] + b[i];

This is **GLSL**, the C-like language our kernels are written in. The GPU runs
threads in groups, and the groups are nested:

- A **workgroup** is a block of threads (64 or 256 here) that runs on one
  **compute unit** (CU). Its threads can share fast on-chip memory (`shared`
  in GLSL; AMD calls it LDS) and wait for each other with `barrier()`.
  Different workgroups can't synchronize within one launch.
- Inside a workgroup, the hardware runs threads in **subgroups** that execute
  in lockstep: AMD calls them *waves* (64 lanes on this GPU), NVIDIA *warps*
  (32). Lanes of a subgroup can exchange values directly: `subgroupAdd` sums a
  value across all 64 lanes in a few instructions, without going through
  memory. If lanes of a subgroup take different branches of an `if`, the
  subgroup runs both branches, each with the lanes that didn't take it masked
  off. This is **divergence**, and the masked lanes' time is lost.

Memory comes in levels, from fastest and smallest to slowest and biggest:

| level | where | size | used for |
|---|---|---|---|
| registers | per thread | a few hundred floats at most | a thread's local variables |
| shared memory (LDS) | per workgroup | 64 KB | data a workgroup works on together |
| caches (L0, L1, L2, Infinity Cache) | automatic | KB to tens of MB | recently used data |
| DRAM | the system's RAM | GBs | everything else |

<!-- figure: gpu | Left: how threads are grouped, from 64-lane subgroups to workgroups on one of the 40 compute units. Right: the memory levels, fastest and smallest at the top. -->

Almost everything about writing fast kernels follows from this picture, and I
state it as three rules, which later chapters cite by number:

1. When neighbouring threads read neighbouring addresses, the hardware merges
   their reads into a few wide transactions: a few whole cache lines (chapter 8)
   instead of a small piece of many. This is **coalescing**, and every kernel
   here arranges its loops so that consecutive threads touch consecutive floats.
2. A read that misses the caches takes hundreds of clock cycles. While one
   subgroup waits, the CU switches to another of the many it keeps resident;
   this is **latency hiding**. The number of resident subgroups is the
   **occupancy**, and it is limited by how many registers and how much shared
   memory each one needs. Chapter 15 shows a kernel that slowed down by about
   20% when launched with more subgroups than fit at once.
3. Data loaded into registers or shared memory should be used as many times as
   possible before it is thrown away. This **reuse** is the whole idea of the
   tiled matrix product (chapter 16), where each number loaded from memory is
   used 64 times.

## Read one: `elementwise.comp`

Here is the core of a real kernel, `gpu/kernels/elementwise.comp`, the one file
that holds all the element-wise operations. It is compiled once per operation
with a name such as `K_ADD` defined, and the `#if` lines pick the formula:

```glsl
layout(local_size_x = 64) in;                 // threads per workgroup

void main() {
  uint i = gl_GlobalInvocationID.x;           // which thread am I?
  if (i >= pc.n) return;                      // the last workgroup can have more threads than entries left
#if defined(K_ADD)
  o[i] = a[i] + b[i];
#elif defined(K_SIGMOID)
  o[i] = 1.0 / (1.0 + exp(-a[i]));
#endif
}
```

The kernel has no loop over the array, because the launch replaces it: for n
entries we ask for ⌈n / 64⌉ workgroups (⌈ ⌉ rounds up), so 1,000 entries take
16 workgroups, which is 1,024 threads. The last 24 threads have no entry, hence
the `return`. The arrays `o`, `a` and `b` are buffers in GPU memory, and `pc.n`
is a small argument sent with the launch (chapter 11 sets up both). Threads i
and i + 1 touch neighbouring addresses, so rule 1 holds here without any effort
on our part; the matrix product of chapter 16 has to pick a thread layout for
each of its loads to get the same.

## The cost of divergence

An `if` that splits a subgroup costs the sum of its two sides, and a loop is
worse: if each lane needs a different number of rounds, the subgroup keeps
going until its *last* lane is done, and the lanes that finished early wait
with their results. Measuring the waste needs no GPU, because the rule is all a
simulation has to know. The loop to simulate is a famous one: the Collatz
sequence, which halves a number if it is even, triples it and adds 1 if it is
odd, and stops at 1. How many rounds that takes jumps around from one number to
the next (6 takes 8 rounds, 7 takes 16, 27 takes 111), and nobody has proved
that it always ends, though it has for every number anyone has tried. Each of
65,536 lanes runs it for its own number. Save this as
`python/mine/lockstep.py`:

```python
import numpy as np

lanes = 1 << 16
n = np.arange(1, lanes + 1)                      # lane i works on the number i + 1
steps = np.zeros(lanes, dtype=int)               # rounds its loop needs: n -> n/2 or 3n + 1, until 1
while (n > 1).any():
    going = n > 1
    n = np.where(going, np.where(n % 2 == 0, n // 2, 3 * n + 1), n)
    steps += going
print(f"rounds per lane: {steps.mean():.1f} on average, {steps.min()} to {steps.max()}")

print("subgroup   rounds run   lanes doing useful work")
for size in (1, 8, 32, 64):
    groups = steps.reshape(-1, size)
    rounds = groups.max(axis=1)                  # a subgroup loops until its last lane is done
    print(f"{size:8} {rounds.mean():12.1f} {steps.sum() / (rounds.sum() * size):15.0%}")

groups = np.sort(steps).reshape(-1, 64)          # the same work, similar lanes side by side
print(f"64, sorted {groups.max(axis=1).mean():10.1f} {steps.sum() / (groups.max(axis=1).sum() * 64):15.0%}")
```

```
$ uv run mine/lockstep.py
rounds per lane: 103.2 on average, 0 to 339
subgroup   rounds run   lanes doing useful work
       1        103.2            100%
       8        160.0             65%
      32        196.7             52%
      64        214.9             48%
64, sorted      103.4            100%
```

Each lane needs 103 rounds on average, and a lane on its own runs exactly that.
In a subgroup of 64 it is nearly certain that some lane has a long sequence, so
the whole subgroup runs 215 rounds and half of the arithmetic units produce
nothing. The wider the subgroup, the bigger the waste: lanes do useful work 65%
of the time in subgroups of 8, 52% in subgroups of 32 (the width of an NVIDIA
warp) and 48% in subgroups of 64 (a wave on this GPU).

The last line does exactly the same work, only with similar lanes sorted next
to each other first, and the useful share climbs from 48% to nearly 100%. Of everything
in this chapter, this is the result I'd keep. A GPU program is rarely fixed by
making each thread cleverer, and often by *arranging the data* so that
neighbours want to do the same thing. (It is also why language models and GPUs
get along so well: a matrix product has no `if` in it at all.)

## Subgroups per compute unit

Rule 2 says that a compute unit hides waiting by keeping many subgroups
resident. How many it needs depends on the kernel's timing, how many fit
depends (in this example) on its registers, and the two can disagree in either
direction. The numbers below are round ones, chosen to show the arithmetic.

Suppose a read takes 500 cycles to come back, and a subgroup has 50 cycles of
arithmetic to do between two reads. One subgroup alone is busy 50 cycles out of
550. To fill the 500 cycles of waiting, 10 others must have work, so 11 are
needed. This is Little's law from chapter 9, the law about how much must be in
flight, applied inside one compute unit.

A subgroup is given its registers when it starts, and it keeps them until it
ends. Each register belongs to one thread, so one register across a whole
subgroup (a *vector register*) holds 4 bytes for each of 64 lanes: 256 bytes.
If the unit that runs the subgroups has 128 KB for registers, that
makes 512 vector registers, and a kernel that needs r registers fits 512 / r
subgroups, rounded down:

| registers the kernel needs | subgroups resident | enough to hide the wait? |
|---:|---:|---|
| 32 | 16 | yes |
| 60 | 8 | not quite |
| 130 | 3 | no: idle more than two thirds of the time |

A variable you keep alive across a memory read therefore has a price, even
though registers are the fastest memory there is, and the price is paid in
subgroups. Going from 32 registers to 60 halves the resident subgroups, from 16
to 8, which is fewer than the 11 the example needs. Tuning a kernel means
trading one for the other: hold more in registers and read memory less often,
or hold less and fit more subgroups to hide the wait.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-10).

- **P1.** A kernel handles 1,000,000 entries in workgroups of 256. How many
  workgroups does it need? How many lanes of the last one have nothing to do?
- **P2.** One side of an `if` costs 10 instructions, the other 30. How many does a
  subgroup spend if all its lanes take the short side? If one lane takes the long
  one?
- **P3.** Take the numbers from *Subgroups per compute unit*: 512 registers,
  reads of 500 cycles. A kernel needs 40 registers and computes for 100 cycles
  between reads. How many subgroups fit, and how many are needed to stay busy?
- **I1.** Compare `n // 256 + 1` with `(n + 255) // 256` for n = 511, 512 and 513.
  Which one is wrong, and when?

## Exercises

1. If the kernel read `a[i * 1024 % n]` instead of `a[i]`, it would read just as
   many numbers. Why would it be slower?
2. In the K_SIGMOID line every lane does the same work. Write a formula with an
   `if` that would cause divergence, then rewrite it without one, using `mix` or
   `max`.
3. A row of X has 1,024 floats, and a subgroup has 64 lanes. How many registers
   does each lane need to hold its share of the row? What limits how long a row
   can be? (Chapter 15 runs into this limit.)

## Further reading

- AMD GPUOpen, Guthmann, "Occupancy explained", 2023: waves, latency hiding, and what limits occupancy, on AMD hardware. <https://gpuopen.com/learn/occupancy-explained/>
- Chips and Cheese, "Microbenchmarking AMD's RDNA 3 Graphics Architecture", 2023: caches, latency and dual issue, measured. <https://old.chipsandcheese.com/2023/01/07/microbenchmarking-amds-rdna-3-graphics-architecture/>
- Khronos, GL_KHR_shader_subgroup: subgroups and `subgroupAdd` in GLSL. <https://github.com/KhronosGroup/GLSL/blob/main/extensions/khr/GL_KHR_shader_subgroup.txt>
- NVIDIA, *CUDA Programming Guide*: the same execution model in NVIDIA's terms. <https://docs.nvidia.com/cuda/cuda-programming-guide/>
- AMD GPUOpen, "AMD GPU architecture programming documentation": the instruction-set manuals. <https://gpuopen.com/amd-gpu-architecture-programming-documentation/>
- Kirk, Hwu and El Hajj, *Programming Massively Parallel Processors*, 4th
  edition, Morgan Kaufmann, 2022. A textbook on GPU programming.
