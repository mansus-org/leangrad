# 11. Talking to a GPU: a Vulkan runtime

**Code:** `gpu/tape_vk.h`, then `gpu/tape_vk.c` (about 550 lines of C). Both
languages drive this one runtime.
**Run:** `lake exe perceptron --backend=vulkan` against `--backend=kompute`, or
`uv run examples/perceptron.py --backend vulkan` against `--backend kompute`.

- **From Lean:** [`LeanGrad/Gpu/Vulkan.lean`](../LeanGrad/Gpu/Vulkan.lean), through [`gpu/lean_vk.c`](../gpu/lean_vk.c). For
  contrast, the Kompute library: [`LeanGrad/Gpu/Kompute.lean`](../LeanGrad/Gpu/Kompute.lean), [`gpu/lean_kompute.cpp`](../gpu/lean_kompute.cpp)
- **From Python:** [`python/src/leangrad/gpu/vulkan.py`](../python/src/leangrad/gpu/vulkan.py) (ctypes, no glue in C). For
  contrast: [`python/src/leangrad/gpu/kompute.py`](../python/src/leangrad/gpu/kompute.py)

The CPU can't call a kernel the way it calls a function. To run one, it writes
the GPU a to-do list and hands it over: it **records** work into a **command
buffer** (launch this kernel on these buffers; then wait; then launch that
one), **submits** the buffer to a **queue**, where the GPU picks it up, and
waits on a **fence**, a flag the GPU raises when it is done. **Vulkan** is the
vendor-neutral standard API for all this; CUDA (NVIDIA) and HIP (AMD) are
vendor-specific ones with more conveniences. Vulkan makes you spell everything
out (every object is created from its own `...CreateInfo` struct, and every
call returns a result you have to check), and still a complete runtime fits in
the 550 or so lines of `gpu/tape_vk.c`. In order, those lines do this:

1. Find a GPU and open a session with it. An *instance* is the connection to
   the Vulkan library, and through it `device_init` finds a *physical device*,
   a GPU as its **driver** describes it (the driver is the software that turns
   Vulkan calls into work for one particular GPU). Then it opens a *logical
   device*, the session with that GPU from which everything else is created,
   and takes a *queue* that accepts compute work. Queues come in *families*
   with different abilities, and `device_init` takes the first family that
   can run compute.
2. Allocate the **buffers**, the GPU's arrays. In Vulkan a buffer is only a
   handle until memory is allocated and bound to it, and that memory comes in
   *types* with different properties. Vulkan calls the CPU side the **host**,
   and the properties that matter here are `DEVICE_LOCAL` (fast for the GPU),
   `HOST_VISIBLE` (the CPU can *map* it into its address space, that is, get
   an ordinary pointer to it) and `HOST_COHERENT` (what the CPU writes there
   reaches the GPU without an explicit flush). On an integrated GPU such as
   the Radeon 8060S, a single type has all three, so the CPU writes inputs
   straight into the buffers the kernels read, and reads results from them
   the same way. Sharing memory like this, with no transfers, is called
   **zero-copy**.
3. Describe what a kernel takes. A layout is a kernel's signature as Vulkan
   sees it, and every kernel here shares one: up to 8 buffers at numbered
   **bindings** (the slots a kernel names as `binding = 0`, `binding = 1`,
   …), plus 16 bytes of **push constants** (small arguments stored in the
   command buffer itself). Vulkan splits the layout in two: a *descriptor set
   layout* lists the buffer slots, and a *pipeline layout* adds the push
   constants.
4. Create a **pipeline** for each kernel. A pipeline is a kernel compiled for
   this GPU, together with its layout. Kernels are written in GLSL and
   compiled ahead of time to **SPIR-V**, a portable bytecode (`glslc`, driven
   by `lakefile.lean`). The runtime hands the SPIR-V to the driver as a
   *shader module* (Vulkan's word for a kernel is *shader*), and the driver
   compiles it to machine code when the pipeline is created. **Specialization
   constants** are values fixed at that moment, so the driver can optimize
   for them (chapter 15). The runtime creates a pipeline the first time a
   kernel is dispatched with given constants, and reuses it after that.
5. Record the **dispatches**, one kernel launch each, into the command
   buffer. Recording one says "run kernel K with these buffers and push
   constants, on G workgroups". The buffers are handed over in a
   **descriptor set**, a small table that says which buffer sits at each
   binding; every dispatch gets its own. GPUs overlap consecutive kernels
   unless told not to, so when one kernel reads what an earlier one wrote, a
   **barrier** must sit between them. Barriers also stop useful overlap, so
   the runtime inserts one only where a dispatch touches a buffer written
   since the last barrier.
6. Submit the command buffer and wait on the fence. The recording is made
   once and replayed at every training step.

<!-- figure: vulkan | The life of the Vulkan runtime. Devices, buffers and pipelines are set up once; the command buffer is recorded once; every training step writes inputs, replays it, and reads results. -->

The table lists the same objects with the place in `tape_vk.c` where each one
is made or used. Keep it open while you read the file, because Vulkan's names
take a while to stop blurring together.

| object | what it is | in `tape_vk.c` |
|---|---|---|
| instance, physical device | the driver, and one GPU it exposes | `device_init` |
| logical device, queue | your session with the GPU, and where work is submitted | `device_init` |
| buffer + device memory | an array the GPU reads and writes | `allocate_buffer` |
| shader module, pipeline | a kernel compiled from SPIR-V to machine code | `pipeline_for` |
| descriptor set | which buffers are bound to a kernel's `binding = i` | `tvk_program_dispatch` |
| push constants | 16 bytes of small arguments recorded with the dispatch | `{m, n, k, u}` |
| specialization constants | values fixed when the pipeline is compiled | `rowfused` (chapter 15) |
| command buffer | a recorded list of dispatches and barriers | `p->commands` |
| fence | how the CPU waits for the GPU | `tvk_program_run` |

## Build it: drive the GPU by hand

From chapter 13 on, the planner decides what to launch. Before it takes over,
launch two kernels by hand. Build the runtime once from the repository root
with `lake build tape_vk`, then save this as `python/mine/byhand.py`:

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

It computes `a * b + b` in two launches. Set it against the six steps above:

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

The 1 in `(2, 1)` is a barrier you never asked for. The runtime saw that the
second launch reads buffer 2, which the first one writes, and put a barrier
in between. Without it, the `add` could start before the `mul` has finished
and read old numbers on some runs but not on others. A missing barrier is a
miserable bug for that reason: it can pass every test you run today.

If you have no GPU, use `Backend(1)`, or whichever number
`vulkaninfo --summary` gives to *llvmpipe*, a Vulkan driver that runs on the
CPU. The results are the same; only the first line differs.

## Design choices for speed

Where a buffer's data is stored, and how it gets there, depends on the kind of
GPU. A discrete GPU, a separate card, has its own memory, so data crosses PCIe
(the connection between the card and the rest of the machine) through a
host-visible "staging" buffer. The Radeon 8060S is part of an **APU**, a
processor that holds both CPU cores and a GPU, and it shares system RAM with
the CPU. Its driver offers a memory type that is both `DEVICE_LOCAL` and
`HOST_VISIBLE`, and `allocate_buffer` asks for that type first, so uploads and
downloads are plain memory copies. Kompute, a C++
library on top of Vulkan and the second backend in this book, gives every
tensor a staging copy plus explicit sync ops. That is the right default for a
discrete GPU. On this machine the same default is pure overhead.

The tape doesn't change between training steps, so I record the command
buffer once and resubmit it at every step. The CPU's cost per step is one
`vkQueueSubmit` and a fence wait, however many kernels there are. CUDA Graphs
and `torch.compile`'s "reduce-overhead" mode work the same way; eager
PyTorch, by contrast, launches every op from Python on every step.

The barrier rule from step 5 needs one flag per buffer, set when a dispatch
writes the buffer and cleared at the next barrier; a dispatch that touches a
flagged buffer gets a barrier in front of it. Together with dependency-level
ordering (chapter 13), the rule gives the perceptron's 18 unfused dispatches
8 barriers. Kompute, which puts one after every dispatch, has 18.

The rule takes a few lines, and since it looks only at which dispatch reads
what, it runs without a GPU. Here are two chains that start from host data
(`a`) and meet in a last dispatch, each dispatch named after the buffer it
writes. Save this as `python/mine/barriers.py`:

```python
reads = {"b1": ["a"], "b2": ["b1"], "b3": ["b2"],     # two chains that start from host data a
         "c1": ["a"], "c2": ["c1"], "c3": ["c2"],
         "d": ["b3", "c3"]}                           # a dispatch is named after the buffer it writes

def barriers(order, reads=reads):
    """The runtime's rule: a barrier before a dispatch that reads a buffer written since the last barrier."""
    written, before = set(), []
    for position, d in enumerate(order):
        if written & set(reads[d]):
            before.append(position)
            written = set()
        written.add(d)
    return before

def level(d):
    return 1 + max((level(r) for r in reads[d] if r in reads), default=0)

orders = {
    "one chain, then the other": ["b1", "b2", "b3", "c1", "c2", "c3", "d"],
    "alternating": ["b1", "c1", "b2", "c2", "b3", "c3", "d"],
    "by level": sorted(reads, key=level),
}

if __name__ == "__main__":
    for name, order in orders.items():
        print(f"{name:26} {len(barriers(order))} barriers   {' '.join(order)}")
    print(f"{'Kompute: after every one':26} {len(reads)} barriers")
    print(f"{max(map(level, reads))} levels, so a barrier before each one after the first: {max(map(level, reads)) - 1}")
```

```
$ uv run mine/barriers.py
one chain, then the other  5 barriers   b1 b2 b3 c1 c2 c3 d
alternating                3 barriers   b1 c1 b2 c2 b3 c3 d
by level                   3 barriers   b1 c1 b2 c2 b3 c3 d
Kompute: after every one   7 barriers
4 levels, so a barrier before each one after the first: 3
```

<!-- figure: c11-barriers | The same seven dispatches in three orders, with the barriers the runtime's rule puts in (heavy lines). Finishing one chain and then the other needs 5; alternating, which is also the order by level, needs 3. -->

The order decides how many barriers there are. Finishing one chain and then the
other takes 5, because the second chain's reads wait on writes that no barrier
has flushed yet. Alternating takes 3: one barrier flushes both chains. That is
the order by level, and it reaches the least that the 4 levels allow, a barrier
before each level but the first. A barrier after every dispatch, which is what
Kompute does, costs 7.

## The two halves of a barrier

"Wait until the first kernel is done" sounds like all anyone could ask of a
barrier, but it is only half of what a Vulkan barrier has to say. A kernel
that has *finished* has not necessarily put its results where the next one
will look: they may still sit in a cache close to the compute unit that wrote
them, while the next kernel's threads, on other units, read an old copy from
further out.

A barrier in Vulkan therefore makes two promises, and you have to ask for
both:

1. Execution: nothing of the later work starts before the earlier work has
   finished. You name the *stages*, the kinds of work on each side, which
   here are compute shaders before compute shaders.
2. Memory: what the earlier work wrote is made *available* (pushed out of the
   writer's caches) and then *visible* (the reader's caches drop their old
   copies). You name the kinds of *access*, here shader writes before shader
   reads.

Ask for the execution half without the memory half and you get a bug in which
the order is right and the numbers are stale. Worse, it tends to appear only
on some GPUs, because on others the two kernels happen to share a cache, so
the code that works on your machine fails on someone else's.

The CPU is one more reader with its own rules, which is why the runtime ends
each recording with a barrier from shader writes to *host* reads. The fence
says that the work is over; the barrier says that the CPU may believe what it
finds in memory.

Add the `barrier()` that a kernel calls in GLSL (chapter 10) and there are
three tools that wait, each at its own scope. Two of them are called
"barrier", which doesn't help:

| tool | who waits | for whom |
|---|---|---|
| `barrier()` in GLSL | threads of one workgroup | the rest of that workgroup |
| pipeline barrier | later work on the queue | earlier work on the queue |
| fence | the CPU | the GPU |

## Timings

The small perceptron (256 × 16) is where the runtime has to earn its 550
lines, because at that size overhead is everything. These are its times from
`lake exe perceptron --backend=... --fuse=...`, and they move by about 10%
from run to run:

| backend | dispatches | barriers | ms/step |
|---|---|---|---|
| direct Vulkan, unfused | 18 | 8 | 0.063 |
| Kompute, unfused | 18 | 18 | 0.094 |
| direct Vulkan, fused | 7 | 4 | 0.041 |
| Kompute, fused | 7 | 7 | 0.066 |

At 512 MiB the GPU work dwarfs all of this, and the two backends tie
(chapter 14). Abstractions cost the most where kernels are tiny, and LLM
decoding, which generates text one token at a time, runs on exactly that kind
of kernel.

## A third backend: WebGPU, in a browser

The book's website runs these programs on the reader's own GPU, through
WebGPU, the web's GPU API:
[`python/src/leangrad/gpu/webgpu.py`](../python/src/leangrad/gpu/webgpu.py)
is a third backend with the same two interfaces. Its terms are Vulkan's under
other names: an adapter and a device, buffers, a compute pipeline per kernel,
a bind group where Vulkan has a descriptor set, and a command encoder whose
compute pass records the dispatches. The kernels are the same GLSL,
translated to WGSL, WebGPU's shading language, by
[`gpu/make_wgsl.py`](../gpu/make_wgsl.py).

Three things differ, and each shows in the code. WebGPU has no push
constants, so every dispatch gets a 16-byte uniform buffer with its m, n, k
and u. It orders the dispatches of a compute pass by itself, so a program
records no barriers: on the website `byhand.py` reports 2 dispatches and 0
barriers. And reading a result back is asynchronous in a browser, so Python
waits for it with Pyodide's `run_sync`, which needs a browser with JSPI
(Chrome and Edge have it).

## Bugs I met on the way

None of these is about speed, but each one fails in a way worth learning to
recognize, and you may meet something like them in your own code.

- Lean links libc++, and Kompute was built against libstdc++, a different C++
  standard library. With two C++ runtimes in one process, an exception thrown
  inside Kompute was not caught by the catch blocks in
  `gpu/lean_kompute.cpp`, so an error inside Kompute, instead of becoming an
  error message, aborted the whole program. The fix (`lakefile.lean`) puts
  Kompute and a private libstdc++ into their own shared library
  (`-static-libstdc++ -Wl,--exclude-libs,ALL`), whose symbols stay inside it.
- Kompute's dispatch barrier only waits for transfers, not for earlier
  dispatches, so two dependent kernels could overlap, and the second could
  read a buffer before the first had finished writing it. The symptom is the
  one from `byhand.py` above: wrong numbers, on some runs only, so a test can
  pass with the bug still there. `nix/kp-memory-barrier.patch` exposes
  `OpMemoryBarrier` to Python, and the Python Kompute backend records one
  after every dispatch to add the missing barrier.
- Object lifetimes can go wrong across languages. A Vulkan program must be
  freed before its device, because freeing the program still goes through
  the device (`tvk_program_free`). Python normally frees in a safe order, but
  not at interpreter exit, where it finalizes reference cycles in arbitrary
  order. In the wrong order, the program's cleanup calls Vulkan with a device
  that no longer exists. That is undefined behaviour: it may go unnoticed, or
  crash the interpreter as it exits, after all the output has printed
  correctly. `vulkan.py`'s `Backend.close` keeps raw handles for this reason;
  its docstring has the story.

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
