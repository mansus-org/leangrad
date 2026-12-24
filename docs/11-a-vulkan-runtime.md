# 11. Talking to a GPU: a Vulkan runtime

**Code:** `gpu/tape_vk.h`, then `gpu/tape_vk.c` (about 550 lines of C). Both
languages drive this one runtime.
**Run:** `lake exe perceptron --backend=vulkan` against `--backend=kompute`, or
`uv run examples/perceptron.py --backend vulkan` against `--backend kompute`.

- **From Lean:** [`LeanGrad/Gpu/Vulkan.lean`](../LeanGrad/Gpu/Vulkan.lean), through [`gpu/lean_vk.c`](../gpu/lean_vk.c). For
  contrast, the Kompute library: [`LeanGrad/Gpu/Kompute.lean`](../LeanGrad/Gpu/Kompute.lean), [`gpu/lean_kompute.cpp`](../gpu/lean_kompute.cpp)
- **From Python:** [`python/src/leangrad/gpu/vulkan.py`](../python/src/leangrad/gpu/vulkan.py) (ctypes, no glue in C). For
  contrast: [`python/src/leangrad/gpu/kompute.py`](../python/src/leangrad/gpu/kompute.py)

The CPU can't call a kernel the way it calls a function. What it can do is
write the GPU a to-do list and post it. It **records** work into a **command
buffer** (launch this kernel on these buffers; then wait; then launch that
one), **submits** the buffer to a **queue**, where the GPU picks it up, and
waits on a **fence**, a flag the GPU raises when it is done. **Vulkan** is the
vendor-neutral standard API for all this; CUDA (NVIDIA) and HIP (AMD) are
vendor-specific ones with more conveniences. Vulkan makes you spell everything
out (every object is created from its own `...CreateInfo` struct, and every
call returns a result you have to check), and still a complete runtime fits in
the 550 or so lines of `gpu/tape_vk.c`. It comes to life in six steps:

1. **Devices.** An *instance* is our connection to the Vulkan library.
   Through it we find a *physical device*, a GPU as its **driver** describes
   it (the driver is the software that turns Vulkan calls into work for one
   particular GPU). Then we open a *logical device*, our session with that
   GPU, from which everything else is created, and take a *queue* that
   accepts compute work. Queues come in *families* with different abilities,
   and `device_init` takes the first family that can run compute.
2. **Buffers.** A **buffer** is a GPU array. In Vulkan a buffer is only a
   handle until memory is allocated and bound to it, and that memory comes in
   *types* with different properties. Vulkan calls the CPU side the **host**,
   and three properties matter here: `DEVICE_LOCAL` (fast for the GPU),
   `HOST_VISIBLE` (the CPU can *map* it into its address space, that is, get
   an ordinary pointer to it) and `HOST_COHERENT` (what the CPU writes there
   reaches the GPU without an explicit flush). On an integrated GPU like this
   one, a single type has all three, so the CPU writes inputs straight into
   the buffers kernels read and reads results the same way: **zero-copy**.
3. **Layouts.** A layout is a kernel's signature, as Vulkan sees it. Every
   kernel here shares one: up to 8 buffers at numbered **bindings** (the slots
   a kernel names as `binding = 0`, `binding = 1`, …), plus 16 bytes of
   **push constants** (small arguments stored in the command buffer itself).
   Vulkan splits it in two: a *descriptor set layout* lists the buffer slots,
   and a *pipeline layout* adds the push constants.
4. **Pipelines.** A **pipeline** is a kernel compiled for this GPU, with its
   layout. Kernels are written in GLSL and compiled ahead of time to
   **SPIR-V**, a portable bytecode (`glslc`, driven by `lakefile.lean`). The
   runtime hands the SPIR-V to the driver as a *shader module* (Vulkan's word
   for a kernel is *shader*), and the driver compiles it to machine code when
   the pipeline is created. **Specialization constants** are values fixed at
   that moment, so the driver can optimize for them (chapter 15). The runtime
   creates a pipeline the first time a kernel is dispatched with given
   constants, and reuses it after that.
5. **Dispatch.** A **dispatch** is one kernel launch. Recording one says "run
   kernel K with these buffers and push constants, on G workgroups". The
   buffers are handed over in a **descriptor set**, a small table that says
   which buffer sits at each binding; every dispatch gets its own. GPUs
   overlap consecutive kernels unless told not to, so when one kernel reads
   what an earlier one wrote, a **barrier** must sit between them. Barriers
   also stop useful overlap, so the runtime inserts one only where a dispatch
   touches a buffer written since the last barrier.
6. **Run.** Submit, wait on the fence. The recording is made once and replayed
   at every training step, so per-step CPU work is one submit and one wait.

<!-- figure: vulkan | The life of the Vulkan runtime. Devices, buffers and pipelines are set up once; the command buffer is recorded once; every training step writes inputs, replays it, and reads results. -->

Here are the same objects again, with where to find each one in the code. Keep
the table open while you read `tape_vk.c`; Vulkan's names take a while to stop
blurring together.

| object | what it is | in `tape_vk.c` |
|---|---|---|
| instance, physical device | the driver, and one GPU it exposes | `device_init` |
| logical device, queue | your connection to the GPU, and where work is submitted | `device_init` |
| buffer + device memory | an array the GPU reads and writes | `allocate_buffer` |
| shader module, pipeline | a compiled kernel (SPIR-V → machine code) | `pipeline_for` |
| descriptor set | which buffers are bound to a kernel's `binding = i` | `tvk_program_dispatch` |
| push constants | 16 bytes of small arguments recorded with the dispatch | `{m, n, k, u}` |
| specialization constants | values fixed when the pipeline is compiled | `rowfused` (chapter 15) |
| command buffer | a recorded list of dispatches and barriers | `p->commands` |
| fence | how the CPU waits for the GPU | `tvk_program_run` |

## Build it: drive the GPU by hand

Before the planner takes over the launching, it's worth launching two kernels
by hand. Build the runtime once from the repository root with
`lake build tape_vk`, then save this as `python/mine/byhand.py`:

```python
import numpy as np
from leangrad.gpu import vulkan
from leangrad.gpu.plan import Dispatch

gpu = vulkan.Backend(0)
print(gpu.device, "- subgroups of", gpu.subgroup_size)

n = 1000
p = gpu.program([n, n, n, n], [])                # four buffers of n floats
groups = (n + 63) // 64                          # enough workgroups of 64 threads
p.dispatch(Dispatch("mul", (2, 0, 1), (0, n, 0, 0), groups))  # buffer 2 = 0 * 1
p.dispatch(Dispatch("add", (3, 2, 1), (0, n, 0, 0), groups))  # buffer 3 = 2 + 1
p.finish([3])

p.write(0, np.arange(n))
p.write(1, np.full(n, 0.5))
p.run()
print("dispatches, barriers:", p.stats())
print(p.read(3)[:5])                             # i * 0.5 + 0.5
p.write(1, np.full(n, 2.0))                      # new data, same recording
p.run()
print(p.read(3)[:5])
```

It computes `a * b + b` in two launches. Compare it with the six steps above:

- `Backend(0)` is step 1, `program([n, n, n, n], [])` step 2.
- `Dispatch("mul", (2, 0, 1), …)` says: run `mul`, bind buffers 2, 0 and 1 to
  bindings 0, 1 and 2, pass the arguments `{m, n, k, u}` = `{0, n, 0, 0}`, on 16
  workgroups. Binding 0 is always the output.
- `write` and `read` are plain memory copies, because the CPU can see the
  buffers. For the same reason `finish([3])`, which names the buffers the host
  will read back, has nothing to do on this backend.
- The second `p.run()` replays the same recording on new data. Nothing was
  recorded again.

```
$ uv run mine/byhand.py
AMD Radeon 8060S Graphics (RADV STRIX_HALO) - subgroups of 64
dispatches, barriers: (2, 1)
[0.5 1.  1.5 2.  2.5]
[ 2.  4.  6.  8. 10.]
```

Look at the barrier count: one, and you never asked for it. The runtime saw
that the second launch reads buffer 2, which the first one writes, and put a
barrier in between. Without it, the `add` could start before the `mul` has
finished and read old numbers — sometimes. That "sometimes" is what makes a
missing barrier such a miserable bug: it can pass every test you run today.

No GPU? Use `Backend(1)`, or whichever number `vulkaninfo --summary` gives to
*llvmpipe*, a Vulkan driver that runs on the CPU. The results are the same;
only the first line differs.

## Three decisions that matter for speed

**1. Zero-copy memory on an APU.** A discrete GPU, a separate card, has its own
memory, so data crosses PCIe (the connection between the card and the rest of
the machine) through a host-visible "staging" buffer. The Radeon 8060S is part
of an **APU**, a processor that holds both CPU cores and a GPU, and it shares
system RAM with the CPU. Its driver offers a memory type that is both
`DEVICE_LOCAL` and `HOST_VISIBLE`, and `allocate_buffer` asks for that first,
so uploads and downloads are plain memory copies. Kompute, a C++ library on
top of Vulkan and our second backend, gives every tensor a staging copy plus
explicit sync ops. That's the right default for a discrete GPU, and on this
machine it's pure overhead, the equivalent of posting a letter to your
flatmate.

**2. Record once, replay forever.** The tape doesn't change between training
steps, so I record the command buffer once and resubmit it at every step. The
CPU's cost per step is one `vkQueueSubmit` and a fence wait, however many
kernels there are. CUDA Graphs and `torch.compile`'s "reduce-overhead" mode
are the same idea; eager PyTorch, by contrast, launches every op from Python
on every step.

**3. Barriers only where needed.** Every barrier also stops kernels from
overlapping, so the runtime keeps a flag per buffer, set when a dispatch writes
the buffer and cleared at the next barrier, and inserts a barrier only when a
dispatch touches a flagged buffer. Together with dependency-level ordering
(chapter 13), that gives the perceptron's 18 unfused dispatches 8 barriers.
Kompute puts one after every dispatch: 18.

## What a barrier really says

"Wait until the first kernel is done" sounds like all anyone could ask of a
barrier. It is only half of it. A kernel that has *finished* has not
necessarily put its results where the next one will look: they may still sit
in a cache close to the compute unit that wrote them, while the next kernel's
threads, on other units, read an old copy from further out.

So a barrier in Vulkan makes two promises, and you have to ask for both:

1. **Execution.** Nothing of the later work starts before the earlier work has
   finished. You name the *stages*, the kinds of work on each side: here,
   compute shaders before compute shaders.
2. **Memory.** What the earlier work wrote is made *available* (pushed out of
   the writer's caches) and then *visible* (the reader's caches drop their old
   copies). You name the kinds of *access*: shader writes before shader reads.

Asking for the first without the second is a classic bug: the order is right
and the numbers are stale. Worse, it tends to appear only on some GPUs, because
on others the two kernels happen to share a cache, so the code that works on
your machine fails on someone else's.

The CPU is one more reader with its own rules. That is why the runtime ends each
recording with a barrier from shader writes to *host* reads. The fence says that
the work is over; the barrier says that the CPU may believe what it finds in
memory.

That makes three tools that wait, at three different scopes, and two of them
are called "barrier", which doesn't help:

| tool | who waits | for whom |
|---|---|---|
| `barrier()` in GLSL | threads of one workgroup | the rest of that workgroup |
| pipeline barrier | later work on the queue | earlier work on the queue |
| fence | the CPU | the GPU |

## What it bought

Was it worth the trouble? Here is the small perceptron (256 × 16), where
overhead is everything (`lake exe perceptron --backend=... --fuse=...`; these
numbers move by about 10% from run to run):

| backend | dispatches | barriers | ms/step |
|---|---|---|---|
| direct Vulkan, unfused | 18 | 8 | 0.063 |
| Kompute, unfused | 18 | 18 | 0.094 |
| direct Vulkan, fused | 7 | 4 | 0.041 |
| Kompute, fused | 7 | 7 | 0.066 |

At 512 MiB the GPU work dwarfs all of this, and the two backends tie
(chapter 14). Abstractions cost the most where kernels are tiny — which, as it
happens, is exactly where LLM decoding lives, one token at a time.

## Three bugs I met on the way

None of these is about speed, but each one fails in a way worth learning to
recognize, and you may meet their relatives in your own code.

- **Two C++ runtimes in one process.** Lean links libc++; Kompute was built
  against libstdc++, a different C++ standard library. With both in one
  process, an exception thrown inside Kompute was not caught by our handlers,
  so an error inside Kompute, instead of becoming an error message, aborted
  the whole program. The fix (`lakefile.lean`) puts Kompute and a
  private libstdc++ into their own shared library
  (`-static-libstdc++ -Wl,--exclude-libs,ALL`), whose symbols stay inside it.
- **Kompute's dispatch barrier** only waits for transfers, not for earlier
  dispatches, so two dependent kernels could overlap, and the second could read
  a buffer before the first had finished writing it. The symptom is the one
  from `byhand.py` above: wrong numbers, only sometimes, so a test can pass
  and the bug still be there. `nix/kp-memory-barrier.patch` exposes
  `OpMemoryBarrier` to Python so we can add the missing barrier.
- **Object lifetimes across languages.** A Vulkan program must die before its
  device, because freeing the program still goes through the device
  (`tvk_program_free`). Python normally frees in a safe order, but not at
  interpreter exit, where it finalizes reference cycles in arbitrary order. In
  the wrong order, the program's cleanup calls Vulkan with a device that no
  longer exists. That is undefined behaviour: it may go unnoticed, or crash the
  interpreter as it exits, after all the output has printed correctly.
  `vulkan.py`'s `Backend.close` keeps raw handles for this reason; its
  docstring has the story.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-11).

- **P1.** Five dispatches: 1 writes B from A, 2 writes C from A, 3 writes D from B
  and C, 4 writes E from A, 5 writes F from D and E. A barrier makes everything
  after it wait for everything before it. Where do you put the fewest barriers?
- **I1.** Push constants are plain bytes. Which float has the same four bytes as
  the unsigned integer 1065353216? Which integer has those of 0.5? Use
  `struct.pack` and `struct.unpack`.

## Exercises

1. Add GPU timestamps: `vkCmdWriteTimestamp` before and after each dispatch,
   a query pool (the GPU-side array the timestamps are written into), and a
   `tvk_program_timings` call. Print a per-kernel profile
   for the perceptron. Which kernel dominates unfused? Fused?
2. Measure the replay overhead: an empty program (no dispatches) run 10,000
   times. That's the floor for any step on this machine.
3. Make the direct backend work on a discrete GPU: allocate device-local
   buffers plus staging buffers, and record copies. Keep the APU path when
   `DEVICE_LOCAL | HOST_VISIBLE` exists.
4. Remove the runtime's automatic barrier (find where `tvk_program_dispatch`
   decides) and run `byhand.py` with a million entries, many times. Do you ever
   see a wrong answer? What does it mean if you don't?

## Further reading

- Khronos, the Vulkan specification. <https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html>
- Khronos, *Vulkan Guide*, "Synchronization": barriers, and why they are needed. <https://docs.vulkan.org/guide/latest/synchronization.html>
- Khronos, the SPIR-V registry. <https://registry.khronos.org/SPIR-V/>
- Google, shaderc, which provides `glslc`. <https://github.com/google/shaderc>
- NVIDIA, "CUDA Graphs": record once, replay many times. <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html>
- Kompute, the Vulkan wrapper compared here. <https://github.com/KomputeProject/kompute>
- Khronos, Vulkan-Docs wiki, "Synchronization Examples": which stages and accesses to name for common cases, starting with one dispatch that reads another's output. <https://github.com/KhronosGroup/Vulkan-Docs/wiki/Synchronization-Examples>
