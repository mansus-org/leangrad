# 33. How the repository fits together

Follow one training step of the perceptron through every layer:

1. `Examples/Perceptron.lean` builds a tape with the builders in
   `LeanGrad/Tape.lean`, then appends the backward pass with `grad`
   (`LeanGrad/Autodiff.lean`).
2. `LeanGrad/Cpu.lean` evaluates it in float64 as the reference;
   `LeanGrad/GradCheck.lean` checks the gradients against central differences.
3. `Gpu.compile` (`LeanGrad/Gpu/Backend.lean`) asks `Plan.ofTape`
   (`LeanGrad/Gpu/Plan.lean`) for buffers and dispatches. `Fusion.find`
   (`LeanGrad/Gpu/Fusion.lean`) turns the matvec … Xᵀg region into one
   `rowfused` pass.
4. The backend (`LeanGrad/Gpu/Vulkan.lean`) calls C through `gpu/lean_vk.c`.
   `gpu/tape_vk.c` creates buffers and pipelines and records the command
   buffer, with the kernels' SPIR-V compiled in from `gpu/kernels/` by
   `lakefile.lean`.
5. Each step, the example writes w and b into their buffers, replays the
   recording, reads the gradients, and updates w and b.

<!-- figure: map | One training step of the perceptron, through the files that handle it. -->

## The same engine twice

Python mirrors steps 1 to 5 file for file, driving the same C runtime through
ctypes. That's why Lean and Python print identical numbers. Read whichever you
prefer; if one is unclear, look the same function up in the other:

| Lean | Python | chapter |
|---|---|---|
| [`LeanGrad/Tape.lean`](../LeanGrad/Tape.lean) | [`leangrad/tape.py`](../python/src/leangrad/tape.py) | 4 |
| [`LeanGrad/Autodiff.lean`](../LeanGrad/Autodiff.lean) | [`leangrad/autodiff.py`](../python/src/leangrad/autodiff.py) | 5 |
| [`LeanGrad/Cpu.lean`](../LeanGrad/Cpu.lean) | [`leangrad/cpu.py`](../python/src/leangrad/cpu.py) | 6 |
| [`LeanGrad/GradCheck.lean`](../LeanGrad/GradCheck.lean) | [`leangrad/gradcheck.py`](../python/src/leangrad/gradcheck.py) | 6 |
| [`LeanGrad/Gpu/Fusion.lean`](../LeanGrad/Gpu/Fusion.lean) | [`leangrad/gpu/fusion.py`](../python/src/leangrad/gpu/fusion.py) | 15 |
| [`LeanGrad/Gpu/Plan.lean`](../LeanGrad/Gpu/Plan.lean) | [`leangrad/gpu/plan.py`](../python/src/leangrad/gpu/plan.py) | 13 |
| [`LeanGrad/Gpu/Backend.lean`](../LeanGrad/Gpu/Backend.lean) | [`leangrad/gpu/backend.py`](../python/src/leangrad/gpu/backend.py) | 13 |
| [`LeanGrad/Gpu/Vulkan.lean`](../LeanGrad/Gpu/Vulkan.lean) | [`leangrad/gpu/vulkan.py`](../python/src/leangrad/gpu/vulkan.py) | 11 |
| [`LeanGrad/Gpu/Kompute.lean`](../LeanGrad/Gpu/Kompute.lean) | [`leangrad/gpu/kompute.py`](../python/src/leangrad/gpu/kompute.py) | 11 |
| [`LeanGrad/Transformer.lean`](../LeanGrad/Transformer.lean) | [`leangrad/transformer.py`](../python/src/leangrad/transformer.py) | 20 |
| [`Examples/Perceptron.lean`](../Examples/Perceptron.lean) | [`python/examples/perceptron.py`](../python/examples/perceptron.py) | 1 to 15 |
| [`Examples/Check.lean`](../Examples/Check.lean) | [`python/tests/test_engine.py`](../python/tests/test_engine.py) | 6 |

Names differ only in style: `matTvec` is `mattvec`, `lowerGroup` is
`lower_group`, `numericGrad` is `numeric_grad`. Three things look different.
Lean's builders run in a monad that carries the tape, where Python's are methods
of a `Tape` object. Lean's `Op` is a type with one case per operation, where
Python's is a string with arguments. And `group?` and `Plan.ofTape` are plain
`group` and `plan`.

On top of the engine, `leangrad/transformer.py` builds a language
model and `leangrad/infer.py` generates with it, while `python/llm/` does the
same with real models and real tools.

The checks run at three levels:
- every op: `lake exe check`, `uv run --group test pytest`;
- the perceptron and transformer examples check their gradients and GPU
  results against the CPU before training, and the decoder checks itself
  against the training tape;
- the benchmarks `gemm.py` and `perceptron.py` check their results against
  numpy and PyTorch before timing (`fusion_slots.py` and `decode.py` time
  kernels that the other checks cover).

## Build it: follow one operation

You added `tanh` along this path. Now follow one that was there already,
without a guide. SiLU's gradient is called `siluBack` in Lean and `silu_back`
in Python and in the kernels:

```
$ git grep -lE "siluBack|silu_back|SILU_BACK" -- ':!docs' ':!site'
LeanGrad/Autodiff.lean
LeanGrad/Cpu.lean
LeanGrad/Gpu/Plan.lean
LeanGrad/Tape.lean
gpu/README.md
gpu/kernels/elementwise.comp
lakefile.lean
python/src/leangrad/autodiff.py
python/src/leangrad/cpu.py
python/src/leangrad/tape.py
```

Open them in the order of the steps above and say in one sentence what each
does with it. If you can, you know the codebase. If one of them surprises you,
that's the file to read next.

## Exercises

1. The Lean engine doesn't have your `tanh`. Add it: `Tape.lean`,
   `Autodiff.lean`, `Cpu.lean`, `Gpu/Plan.lean` and a case in
   `Examples/Check.lean`. The kernel is there already. Where does the compiler
   tell you what is missing, where Python would have let you run?
2. Break one kernel on purpose, for example by dropping a barrier in
   `sum.comp`. Which of the checks notice?

## Further reading

- *The Lean Language Reference*, "Foreign Function Interface" and "Lake". <https://lean-lang.org/doc/reference/latest/Run-Time-Code/Foreign-Function-Interface/>, <https://lean-lang.org/doc/reference/latest/Build-Tools-and-Distribution/Lake/>
- Python documentation, `ctypes`: calling C from Python. <https://docs.python.org/3/library/ctypes.html>
