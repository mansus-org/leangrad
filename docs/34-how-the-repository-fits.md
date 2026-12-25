# 34. A map of the repository

The chapters so far opened the repository one part at a time: the tape in
chapter 4, the GPU planner in chapter 13, fusion in chapter 15, and so on.
This one follows a single training step of the perceptron through every layer
of the code:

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
ctypes, which is why Lean and Python print identical numbers. Read whichever
you prefer. When a line puzzles you in one language, look the same function up
in the other; often it is plainer there:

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

Most names differ only in style: `matTvec` is `mattvec`, `lowerGroup` is
`lower_group`, `numericGrad` is `numeric_grad`. `group?` and `Plan.ofTape`
change more than their spelling and become plain `group` and `plan` (Python
doesn't allow a `?` in a name). Past the names, the real differences are few:
Lean's builders run in a monad that carries the tape (chapter 32), where
Python's are methods of a `Tape` object, and Lean's `Op` is a type with one
case per operation, where Python's is a string with arguments.

On top of the engine, `leangrad/transformer.py` builds a language
model and `leangrad/infer.py` generates with it, while `python/llm/` does the
same with real models and real tools.

## The whole tree

The training step above never leaves `Examples/`, `LeanGrad/` and `gpu/`, and
the rest of the tree is bigger. The table gives each top-level directory, what
it holds and the chapters that use it. Each directory, or the directory above
it, has a README that says what is inside and where to start, and `readme.md`
at the root has the same map, in case you lose this page.

| directory | what it holds | chapters |
|---|---|---|
| `LeanGrad/` | the engine in Lean: tape, autodiff, CPU reference, gradient check, GPU planner, fusion, the two backends, and a small transformer | 4 to 6, 11, 13, 15, 20, 31 |
| `Examples/` | the programs that run the Lean engine: `Perceptron.lean` (the whole pipeline on one model) and `Check.lean` (every op, checked) | 1 to 15 |
| `gpu/` | the Vulkan runtime in C (`tape_vk.c`), the glue that lets Lean call it and Kompute, and every kernel, in GLSL (`kernels/`); Lean and Python share the runtime and the kernels | 11, 12, 15, 16, 20, 22 |
| `python/src/leangrad/` | the same engine in Python, file for file, plus `transformer.py` and `infer.py` | 4 to 6, 11, 13, 15, 20, 22 |
| `python/examples/` | programs that run the Python engine: the perceptron, and the transformer's training, generation and GRPO | 1 to 15, 20, 22, 25 |
| `python/bench/` | the benchmarks: the perceptron step against PyTorch, the fused kernel's launch sizes, matrix products, and where a generated token's time goes | 14 to 16, 22 |
| `python/llm/` | real models, with PyTorch and llama.cpp: data cleaning, distillation and fine-tuning, verifiable rewards, the System One model, LoRA and quantization | 26 to 30 |
| `python/tests/` | the pytest checks: every op, the fusion pass, rewards and calibration, data cleaning, LoRA, quantization, and the answers to the warm-ups | 6, 26 to 30 |
| `docs/` | this book: the chapters, the answers, the glossary, and how the book was checked | |
| `site/` | the programs that turn `docs/` and the code into the website, the PDF and the EPUB, with their figures, styles and fonts | |
| `nix/` | the Nix recipe for Kompute and its patch; everything else in the environment comes straight from nixpkgs | 11, 32 |

At the root, `lakefile.lean` builds the Lean library, the kernels and the C
runtime (chapter 32), and `shell.nix` describes the environment (chapter 33).
`python/pyproject.toml` lists the Python packages, and `python/uv.lock` pins
their versions. Your own programs go in `python/mine/`, which git ignores, so
your experiments can be as untidy as they need to be.

## Three levels of checks

I run the checks at three levels, each at a larger scale than the one before.
None of them catches everything, and the last column says what each one
misses:

| level | what runs | what it catches | what it can't catch |
|---|---|---|---|
| every op | `lake exe check`, `uv run --group test pytest` | a wrong VJP rule (each op's gradient against central differences) and a wrong kernel (each op's GPU results, forward and backward, against the CPU) | mistakes that only appear at large sizes or when ops combine: each op is checked alone, on tensors of a few rows and columns |
| whole programs | the perceptron and transformer examples check their gradients and GPU results against the CPU before training; the decoder checks itself against the training tape | mistakes in how the ops fit together at the sizes the programs use: the plan, fusion, the decoder's cache and its packed weights | whether training works, because they check before it starts (the losses printed during training tell you that); and the transformer and the decoder print their errors without stopping, so read them |
| benchmarks | `perceptron.py` checks every engine's gradients against PyTorch's before timing it, and won't time one that disagrees; `gemm.py` times first, then prints the tiled kernel's error against numpy next to its speed | a kernel that got faster by computing something else, at the sizes being timed (`gemm.py` only reports it, so read its last column) | `fusion_slots.py` and `decode.py` check nothing themselves: they time kernels that the other checks cover |

## Build it: follow one operation

In chapters 7 and 12 you added `tanh` to the Python side of this path. Now
follow an operation that was there already, without a guide. SiLU's gradient
is called `siluBack` in Lean and `silu_back` in Python and in the kernels:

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
file does with SiLU's gradient. If you can do that for all ten, you know this
codebase, and any file that surprises you is the next one to read.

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
