# 10. How a GPU runs your code

You write one function, the **kernel**, and launch it over a grid of
**threads** (also called *invocations*). Each thread runs the same code and
uses its index to pick its piece of work, like a loop body where the loop
runs in parallel:

    // elementwise.comp: thread i computes entry i
    uint i = gl_GlobalInvocationID.x;
    if (i < n) o[i] = a[i] + b[i];

Threads are grouped:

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

Three rules follow:

1. **Coalescing.** When neighbouring threads read neighbouring addresses, the
   hardware merges their reads into a few wide transactions. Every kernel here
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
for ⌈n / 64⌉ workgroups, and 1,000 entries take 16 of them, 1,024 threads. The
last 24 threads have no entry, hence the `return`. The arrays `o`, `a` and `b`
are buffers, and `pc.n` is a small argument sent with the launch. Threads i and
i + 1 touch neighbouring addresses, so rule 1 holds without any effort. Other
kernels have to work for it.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-10).

- **P1.** A kernel handles 1,000,000 entries in workgroups of 256. How many
  workgroups does it need? How many lanes of the last one have nothing to do?
- **P2.** One side of an `if` costs 10 instructions, the other 30. How many does a
  subgroup spend if all its lanes take the short side? If one lane takes the long
  one?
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
