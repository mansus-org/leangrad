# 4. A GPU runtime from scratch: Vulkan compute

**Read:** `gpu/tape_vk.h`, `gpu/tape_vk.c` (about 550 lines of C), then
`gpu/lean_vk.c` (the Lean FFI) and `python/src/leangrad/gpu/vulkan.py` (ctypes).
For contrast: `gpu/lean_kompute.cpp`, `leangrad/gpu/kompute.py`, and
`nix/kompute.nix`.
**Run:** `lake exe perceptron --backend=vulkan` vs `--backend=kompute`.

## What a GPU program is made of

CUDA hides most of this; Vulkan makes you write it, which is the point here.

| object | what it is | in `tape_vk.c` |
|---|---|---|
| instance, physical device | the driver, and one GPU it exposes | `device_init` |
| logical device, queue | your connection to the GPU, and where work is submitted | `device_init` |
| buffer + device memory | an array the GPU reads and writes | `allocate_buffer` |
| shader module, pipeline | a compiled kernel (SPIR-V → machine code) | `pipeline_for` |
| descriptor set | which buffers are bound to a kernel's `binding = i` | `tvk_program_dispatch` |
| push constants | 16 bytes of small arguments recorded with the dispatch | `{m, n, k, u}` |
| specialization constants | values fixed when the pipeline is compiled | `rowfused` (lesson 8) |
| command buffer | a recorded list of dispatches and barriers | `p->commands` |
| fence | how the CPU waits for the GPU | `tvk_program_run` |

## Three decisions that matter for speed

**1. Zero-copy memory on an APU.** A discrete GPU has its own memory, so data
crosses PCIe through a host-visible "staging" buffer. The Radeon 8060S shares
system RAM with the CPU, and the driver offers a memory type that is both
`DEVICE_LOCAL` (full GPU speed) and `HOST_VISIBLE` (the CPU can map it).
`allocate_buffer` asks for that first. The CPU writes inputs straight into the
buffers the kernels read, so uploads and downloads are just memcpy. Kompute
gives every tensor a staging copy plus explicit sync ops, the right default
for a discrete GPU and pure overhead here.

**2. Record once, replay forever.** The tape doesn't change between training
steps, so the command buffer is recorded once and resubmitted each step.
Per-step CPU cost is one `vkQueueSubmit` plus a fence wait, whatever the
number of kernels. This is the same idea as CUDA Graphs and `torch.compile`'s
"reduce-overhead" mode. Eager PyTorch launches every op from Python on every
step.

**3. Barriers only where needed.** A barrier tells the GPU that later work
must see earlier writes. It also stops the GPU from overlapping kernels. Our
runtime tracks which buffers were written since the last barrier, and inserts
one only when a dispatch touches such a buffer. Combined with dependency-level
ordering (lesson 6), the perceptron's 18 unfused dispatches need 8 barriers;
Kompute puts one after every dispatch (18).

## What it bought

On the small perceptron (256 × 16), where overhead is everything
(`lake exe perceptron --backend=... --fuse=...`; these move by about 10% from
run to run):

| backend | dispatches | barriers | ms/step |
|---|---|---|---|
| direct Vulkan, unfused | 18 | 8 | 0.063 |
| Kompute, unfused | 18 | 18 | 0.094 |
| direct Vulkan, fused | 7 | 4 | 0.041 |
| Kompute, fused | 7 | 7 | 0.066 |

At 512 MiB the GPU work dwarfs all of this and the two backends tie
(lesson 7). Abstractions cost the most where kernels are tiny, which is
exactly where LLM decoding lives (one token at a time).

## Gotchas met on the way (keep these)

- **Two C++ runtimes in one process.** Lean links libc++; Kompute was built
  against libstdc++. Exceptions thrown by one runtime were not caught by the
  other's handlers, so they aborted the process. The fix (`lakefile.lean`) puts
  Kompute and a private libstdc++ into their own shared library
  (`-static-libstdc++ -Wl,--exclude-libs,ALL`).
- **Kompute's dispatch barrier** only waits for transfers, not for earlier
  dispatches, so two dependent kernels could race. `nix/kp-memory-barrier.patch`
  exposes `OpMemoryBarrier` to Python so we can add the missing barrier.
- **Object lifetimes across languages.** A Vulkan program must die before its
  device. Python normally frees in a safe order, but not at interpreter exit,
  where it finalizes reference cycles in arbitrary order. `vulkan.py`'s
  `Backend.close` keeps raw handles for this reason; its docstring has the
  story.

## Exercises

1. Add GPU timestamps: `vkCmdWriteTimestamp` before and after each dispatch,
   a query pool, and a `tvk_program_timings` call. Print a per-kernel profile
   for the perceptron. Which kernel dominates unfused? Fused?
2. Measure the replay overhead: an empty program (no dispatches) run 10,000
   times. That's the floor for any step on this machine.
3. Make the direct backend work on a discrete GPU: allocate device-local
   buffers plus staging buffers, and record copies. Keep the APU path when
   `DEVICE_LOCAL | HOST_VISIBLE` exists.
