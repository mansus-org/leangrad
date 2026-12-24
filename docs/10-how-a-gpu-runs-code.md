# 10. How a GPU runs your code

You write one function, the **kernel**, and launch it over a grid of
**threads** (also called *invocations*). Each thread runs the same code and
uses its index to pick its piece of work, like the body of a loop whose
iterations all run at once:

    // elementwise.comp: thread i computes entry i
    uint i = gl_GlobalInvocationID.x;
    if (i < n) o[i] = a[i] + b[i];

This is **GLSL**, the C-like language our kernels are written in. The threads
don't run as one big crowd; they are grouped, twice over:

- A **workgroup** is a block of threads (64 or 256 here) that runs on one
  **compute unit** (CU). Its threads can share fast on-chip memory (`shared`
  in GLSL; AMD calls it LDS) and wait for each other with `barrier()`.
  Different workgroups can't synchronize within one launch.
- Inside a workgroup, the hardware runs threads in **subgroups** that execute
  in lockstep: AMD calls them *waves* (64 lanes on this GPU), NVIDIA *warps*
  (32). Lanes of a subgroup can exchange values directly (`subgroupAdd` sums a
  value across all 64 lanes in a few instructions, no memory involved). If
  lanes of a subgroup take different branches of an `if`, both branches run
  with some lanes masked off: **divergence**, which costs time.

Memory comes in levels, from fastest and smallest to slowest and biggest:

| level | where | size | used for |
|---|---|---|---|
| registers | per thread | a few hundred floats at most | a thread's local variables |
| shared memory (LDS) | per workgroup | 64 KB | data a workgroup works on together |
| caches (L0, L1, L2, Infinity Cache) | automatic | KB to tens of MB | recently used data |
| DRAM | the system's RAM | GBs | everything else |

<!-- figure: gpu | Left: how threads are grouped, from 64-lane subgroups to workgroups on one of the 40 compute units. Right: the memory levels, fastest and smallest at the top. -->

Almost everything about writing fast kernels comes out of this picture, and it
boils down to three rules (later chapters refer to them by number):

1. **Coalescing.** When neighbouring threads read neighbouring addresses, the
   hardware merges their reads into a few wide transactions: a few whole cache
   lines (chapter 8) instead of a small piece of many. Every kernel here
   arranges its loops so that consecutive threads touch consecutive floats.
2. **Latency hiding.** A read that misses the caches takes hundreds of clock
   cycles. A CU keeps many subgroups resident and switches to another one while
   a subgroup waits. The number of resident subgroups is the **occupancy**, and
   it is limited by how many registers and how much shared memory each one
   needs. Chapter 15 shows a kernel that slowed down by about 20% when launched
   with more subgroups than fit at once.
3. **Reuse.** Data loaded into registers or shared memory should be used as
   many times as possible before being thrown away. This is the whole idea of
   the tiled matrix product (chapter 16).

## Read one: `elementwise.comp`

Here is the core of a real kernel, `gpu/kernels/elementwise.comp`. One file
holds all the element-wise operations. It is compiled once per operation, with
a name like `K_ADD` defined, and the `#if` lines pick the formula:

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

There is no loop over the array. The loop is the launch: for n entries we ask
for ⌈n / 64⌉ workgroups (⌈ ⌉ rounds up), and 1,000 entries take 16 of them,
1,024 threads. The last 24 threads have no entry, hence the `return`. The
arrays `o`, `a` and `b` are buffers in GPU memory, and `pc.n` is a small
argument sent with the launch (chapter 11 sets up both). Threads i and i + 1
touch neighbouring addresses, so rule 1 holds without any effort on our part.
Other kernels will have to work for it.

## What divergence costs

An `if` that splits a subgroup costs the sum of its two sides. A loop is worse.
If each lane needs a different number of rounds, the subgroup keeps going until
its *last* lane is done, and the others wait with their results, like a convoy
that moves at the speed of its slowest truck. How bad is that? You don't need a
GPU to find out, only the rule. Save this as `python/mine/lockstep.py`:

```python
import numpy as np

rng = np.random.default_rng(0)
lanes = 1 << 16
steps = rng.geometric(1 / 20, lanes)             # rounds each lane's loop needs: 20 on average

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
subgroup   rounds run   lanes doing useful work
       1         20.0            100%
       8         53.6             37%
      32         79.6             25%
      64         93.1             21%
64, sorted       20.1             99%
```

Each lane needs 20 rounds on average, and alone, that is what it runs. In a
group of 64 it is nearly certain that some lane is unlucky, so the whole group
runs 93, and four fifths of the arithmetic units produce nothing. Wider
subgroups make it worse.

The last line does exactly the same work, only with similar lanes sorted next
to each other first, and almost all of the waste is gone. Of everything in this
chapter, this is the lesson I'd keep: you rarely fix a GPU program by making
each thread cleverer, and often by *arranging the data* so that neighbours want
to do the same thing. (It is also why language models and GPUs get along so
well. A matrix product has no `if` in it at all.)

## How many subgroups fit

Rule 2 said that a compute unit hides waiting by keeping many subgroups
resident. How many does it want, and how many can it have? Two small
calculations answer both, with round numbers chosen to show the arithmetic.

**How many it wants.** Suppose a read takes 500 cycles to come back, and a
subgroup has 50 cycles of arithmetic to do between two reads. One subgroup alone
is busy 50 cycles out of 550. To fill the 500 cycles of waiting, 10 others must
have work, so 11 are needed. This is chapter 9's law about things in flight,
inside one compute unit.

**How many it can have.** Registers are allotted when a subgroup starts and stay
taken until it ends. Registers belong to one thread each, so one register
across a whole subgroup, a *vector register*, holds 4 bytes for each of 64
lanes: 256 bytes. If the unit that runs them has 128 KB for registers, that
makes 512 of them, and a kernel that needs r registers fits 512 / r subgroups,
rounded down:

| registers the kernel needs | subgroups resident | enough to hide the wait? |
|---:|---:|---|
| 32 | 16 | yes |
| 60 | 8 | not quite |
| 130 | 3 | no: idle more than two thirds of the time |

So a variable you keep alive across a memory read isn't free, even though
registers are the fastest memory there is: you pay for it in subgroups that
don't fit. Tuning a kernel means haggling between the two, holding more in
registers and reading less, or holding less and waiting better.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-10).

- **P1.** A kernel handles 1,000,000 entries in workgroups of 256. How many
  workgroups does it need? How many lanes of the last one have nothing to do?
- **P2.** One side of an `if` costs 10 instructions, the other 30. How many does a
  subgroup spend if all its lanes take the short side? If one lane takes the long
  one?
- **P3.** Take the numbers of "How many subgroups fit": 512 registers, reads of 500
  cycles. A kernel needs 40 registers and computes for 100 cycles between reads.
  How many subgroups fit, and how many are needed to stay busy?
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
