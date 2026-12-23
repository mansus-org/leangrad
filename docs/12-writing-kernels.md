# 12. Writing kernels

**Code:** `gpu/kernels/`: `common.glsl` first (what every kernel shares), then
`elementwise.comp`, `sum.comp`, `matvec.comp`, `mattvec_partial.comp`,
`segsum.comp`, `outer.comp`. One kernel (or one family) per file, a few lines of
GLSL each, compiled to SPIR-V by `glslc` (`kernels` in `lakefile.lean`).
**Run:** `lake exe check` runs every kernel against the CPU.

Almost every kernel is one of a handful of patterns. Here they are, from the
easiest to the hardest.

**Element-wise (one thread per element).** `add`, `mul`, `sigmoid`, …:
`i = gl_GlobalInvocationID.x; if (i < n) o[i] = f(a[i], b[i])`. Neighbouring
threads touch neighbouring addresses, so a subgroup's loads merge into a few
wide memory transactions. That's **coalescing**, the first rule of GPU memory.

**Reduction inside a workgroup (`sum`).** Each thread sums a strided slice,
then the workgroup halves the active threads at each step through `shared`
memory, a tree of depth log₂(256) = 8. It uses one workgroup, so one compute
unit out of 40: fine for the tiny vectors it gets here, and a bottleneck on
big ones (exercise 2).

**One subgroup per row (`matvec`).** Each subgroup takes a row of A. Its
lanes read the row side by side (coalesced), each keeps a partial dot product,
and `subgroupAdd` combines them. The rows are **grid-strided**
(`r += total subgroups`), so the kernel is correct for any launch size and any
subgroup size (64 on the Radeon, 8 on llvmpipe).

**A column reduction in two passes (`mattvec_partial` + `segsum`).** Aᵀy
sums down the columns, over all 131,072 rows. One thread per column gives
1,024 threads, too few to keep memory busy. So pass 1 splits the rows into
chunks of 512 and writes a partial result per chunk. Pass 2 (`segsum`) adds
the chunks up, again with several threads per column. Float atomics could do
it in one pass, but in an order that changes from run to run, which breaks
determinism (chapter 6).

**Row-wise (one workgroup per row).** For ops that need a whole row: softmax
needs the row's maximum and sum, RMSNorm its mean square (`softmax.comp`,
`rmsnorm.comp`, `cross_entropy.comp`).

**Gather and scatter.** Read or write at computed indices. An embedding lookup
gathers table rows by token id (`embed.comp`); its gradient scatters rows back,
adding where several tokens hit the same row.

**Fused** and **tiled** kernels have a chapter each: 15 and 16.

## Read two: `sum` and `matvec`

The patterns are easier to see in the code. Here is all of `sum.comp`'s `main`:

```glsl
shared float partial[256];                         // on-chip, seen by this workgroup only

void main() {
  uint t = gl_LocalInvocationID.x;
  float s = 0.0;
  for (uint i = t; i < pc.n; i += 256) s += a[i];  // my slice: t, t + 256, t + 512, ...
  partial[t] = s;
  barrier();
  for (uint stride = 128; stride > 0; stride /= 2) {
    if (t < stride) partial[t] += partial[t + stride];
    barrier();
  }
  if (t == 0) o[0] = partial[0];
}
```

Follow thread 3. It adds every 256th entry, starting at entry 3, and posts its
total. In the first round it adds what thread 131 posted, in the second what
thread 67 holds, then 35, 19, 11, 7, then nothing: from stride 2 on it only
waits. Every read of `partial[t + stride]` needs the other thread to have
*finished* its previous round, and that is what the `barrier()` is for. Remove
it and the kernel still runs, and sometimes is right.

And the loop of `matvec.comp`, where a whole subgroup shares a row:

```glsl
for (uint r = first; r < rows; r += subgroups) {   // my rows: every so-many-th
  float s = 0.0;
  for (uint j = gl_SubgroupInvocationID; j < cols; j += gl_SubgroupSize)
    s += A[r * cols + j] * x[j];                   // lane l reads entries l, l + 64, ...
  s = subgroupAdd(s);                              // add across the lanes
  if (subgroupElect()) o[r] = s;                   // one lane writes the result
}
```

There is no `shared` and no `barrier()`. Lanes of a subgroup run in lockstep, so
`subgroupAdd` can add their values directly from registers. In both kernels the
shape is the same: split, sum the parts separately, combine. The only choice is
*where* the combining happens: registers (64 lanes), shared memory (256
threads), or a second kernel (everyone).

## Races

Why not let all threads add into one number, `total += a[i]`? Because `+=` isn't
one step. It is a load, an addition and a store, and other threads can act in
between. With two threads that each add 1, there are few enough orders to try
them all. Save as `python/mine/race.py`:

```python
from collections import Counter
from itertools import combinations

def run(order):
    """Two threads each do `total = total + 1` as three steps; `order` says who moves next."""
    total, register, step = 0, [0, 0], [0, 0]
    for thread in order:
        if step[thread] == 0:
            register[thread] = total             # load
        elif step[thread] == 1:
            register[thread] += 1                # add
        else:
            total = register[thread]             # store
        step[thread] += 1
    return total

orders = [[int(i not in mine) for i in range(6)] for mine in combinations(range(6), 3)]
print(len(orders), "possible orders, totals:", dict(Counter(run(o) for o in orders)))
print("an order that loses one:", next(o for o in orders if run(o) == 1))
```

```
$ uv run mine/race.py
20 possible orders, totals: {2: 2, 1: 18}
an order that loses one: [0, 0, 1, 0, 1, 1]
```

Only two of the twenty orders give the right answer: the ones where one thread
goes entirely before the other. In all others, both load 0, both compute 1, and
one of the additions is lost. (On hardware the orders aren't equally likely,
which makes it worse: a race can stay hidden through a thousand tests.)

This is a **data race**: two threads use the same address at the same time and
at least one writes. There are three ways out.

- **Don't share.** Give every thread its own place to write, and combine
  afterwards. All our kernels do this, and the patterns above are ways to do it.
- **Take turns.** A barrier separates the writing from the reading.
- **Atomics.** `atomicAdd` does the load, the addition and the store as one step
  that nobody can interrupt. The total is right for integers. For floats it is
  right up to rounding, but the order of the additions differs from run to run,
  and with it the last digits. Threads that all want the same address also have
  to queue for it, so a hot atomic is as sequential as one thread.

## Kernel arguments

The runtime fixes one interface for every kernel: up to 8 storage buffers
(binding 0 is the output) and four 32-bit push constants `{m, n, k, u}`. A
float operand travels as the bits of `u` (`uintBitsToFloat`). This keeps the
runtime generic: adding a kernel means adding GLSL and a name in
`lakefile.lean`, with no C changes. The cost is a little ceremony in the
lowering (chapter 13).

## Build it: the kernel for `tanh`

Chapter 7 left a failing test: `unknown kernel tanh`. The operation is
element-wise, so it belongs in `gpu/kernels/elementwise.comp`. Add two formulas
next to the sigmoid's:

```glsl
#elif defined(K_TANH)
  o[i] = tanh(a[i]);
#elif defined(K_TANH_BACK)     // a = tanh's output s, b = the incoming gradient g
  o[i] = b[i] * (1.0 - a[i] * a[i]);
```

`tanh_back` has two inputs, so it also needs the second input buffer. Near
the top of the file, add it to the list of operations that declare `b`:

```glsl
#if defined(K_ADD) || defined(K_SUB) || defined(K_MUL) || defined(K_SIGMOID_BACK) \
 || defined(K_SILU_BACK) || defined(K_TANH_BACK)
```

Finally, tell the build about them. In `lakefile.lean`, the list `kernels` pairs
each kernel's name with its file:

```lean
("tanh", "elementwise"), ("tanh_back", "elementwise"),
```

Rebuild the runtime, which embeds the kernels, and run the tests again:

```
$ lake build tape_vk          # from the repository root
$ cd python
$ uv run --group test pytest -q -k tanh
..                                                                       [100%]
2 passed, 43 deselected in 0.13s
```

Both pass: the gradient against central differences, and now the GPU's
float32 against the CPU's float64, to within 10⁻⁵. You changed no C and
nothing in the planner. `lower_node` in `plan.py` sends any operation it doesn't
know to the element-wise case, one thread per entry, and that is
exactly right here.

This is the complete path of an operation: a builder, a rule, a reference
value, a test, a kernel. Every operation of the transformer in Part III was
added the same way.

## Warm-ups

On paper (P) and in the Python interpreter (I). [Answers](answers.md#chapter-12).

- **P1.** Each pass of a reduction turns every 256 numbers into one. How many
  passes does it take to sum a million numbers, and how many numbers are left after
  each?
- **I1.** A tree is not only faster. Let `x = np.full(10_000_000, 0.1, np.float32)`.
  Compare `np.cumsum(x)[-1]`, which adds one number at a time, with `x.sum()`,
  which adds in a tree. The true sum is 1,000,000. Why is one so far off?

## Exercises

1. **Speed of light.** Write `stream`, a kernel that only reads X and sums it
   (one subgroup per row, partials per subgroup, then `segsum`). Benchmark it
   at 512 MiB. That's the fastest any one-pass algorithm over X can run on
   this machine. How close is `rowfused` (chapter 15)?
2. Turn `sum` into a two-pass reduction like `matvec` + `segsum`, and measure
   it on a 10⁸-element vector.
3. `matvec` gives each subgroup one row of 1,024 floats: 16 loads per lane.
   Try two rows per subgroup per iteration. More loads in flight per wave
   helps latency hiding. Measure.
4. Read the disassembly: `RADV_DEBUG=shaders lake exe perceptron 2> dump.txt`
   prints every kernel's machine code. Find `matvec`'s loads
   (`buffer_load_b32`), the cross-lane reduction (`DPP` or `ds_swizzle`), and
   count the instructions.
5. Write the kernel for the `relu` of chapter 7's exercise, and its gradient.
   Can you do it without an `if`?

## Further reading

- Harris, "Optimizing Parallel Reduction in CUDA", NVIDIA. Seven versions of a GPU sum, each faster than the last. <https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf>
- McCool, Robison and Reinders, *Structured Parallel Programming: Patterns for
  Efficient Computation*, Morgan Kaufmann, 2012. The patterns of this chapter,
  in depth.
- PyTorch documentation, "Reproducibility": why some GPU operations give different results run to run. <https://docs.pytorch.org/docs/stable/notes/randomness.html>
