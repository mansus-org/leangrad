# 27. How the repository fits together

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

Python mirrors steps 1 to 5 file for file (`python/src/leangrad/`), driving the
same C runtime through ctypes. That's why Lean and Python print identical
numbers. On top of the engine, `leangrad/transformer.py` builds a language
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
