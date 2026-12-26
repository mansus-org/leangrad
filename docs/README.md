# The LeanGrad Book

### Machine learning and GPU computing, from first principles

This book explains everything in this repository, and it assumes only that you
can program: no calculus beyond "slope of a line", no GPU experience, no Lean.
It starts from "what is a gradient, as a program" and goes a long way from
there: to a fused GPU kernel that beats PyTorch, to distilling a 35B
mixture-of-experts model into a 0.8B one, to training a model with a program
for a judge, in maths and in Python, to a model that teaches itself one skill,
and to a chat model turned into one that writes nothing: it reads a text and a
closed question and returns a probability for each allowed answer.

You write code all the way through. In Part I you build an autodiff engine in
small files of your own, then read the real one and add an operation to it. In
Part II that operation gets a GPU kernel, and you teach the compiler to fuse
it. Part III, like Part I, has you build each piece before you open the
full-size version: a tokenizer, attention, a model that learns to copy, Adam
and a cache. You also build small working copies of the parts inside
DeepSeek-V4 and LongCat-2.0. Part IV is about what to do with a model once it
is trained, and each of its methods starts small, on real data: a neuron that
already computes OR learns AND from a checker, a reward model learns from
44,000 human preferences, a spam filter teaches itself, before the method runs
on a real model.

On the website you can run most of that code where you read it: a Python
block that is a whole program has a Run button, and runs in your browser, with
numpy and the book's engine. Files the book saves in `python/mine/` are kept
in your browser, so later programs import your version. Chapters 1 to 7 and 17
to 22 end with an exercise, code with blanks to fill in, and a Check button
that tests it. In Chrome and Edge the GPU programs run too, on your own GPU
through WebGPU: chapter 11's by hand, and the perceptron, the transformer and
its decoder, from a Run here button beside their commands. What needs a real
model (Part IV's training runs) or PyTorch still runs on your own machine.

The book's factual claims were checked twice, in December 2026. Claims about
the code were read in the code and then confirmed by running it, and measured
numbers were compared with the raw output of their runs (medians where runs
vary). A fact about hardware, a model or a tool had to agree with the vendor's
or project's documentation and with a second source, such as the GPU driver or
a model's configuration file. Statements from the literature were checked
against the original papers, each one resolved through arXiv or Crossref. Last
of all, the programs you type were copied back out of the finished text and run
again. [Checking this book](verification.md) has the full record,
including the claims that the checks changed.

## Contents

### Part I: Learning is optimization

1. [Models, data and loss](01-models-data-loss.md)
2. [Derivatives and gradient descent](02-gradient-descent.md)
3. [Vectors, matrices and shapes](03-matrices-and-shapes.md)
4. [A computation is data: the tape](04-the-tape.md)
5. [The chain rule, run backwards](05-reverse-mode.md)
6. [Trusting numbers: floating point and
   checking](06-floating-point-and-checking.md)
7. [An operation of your own, and a second layer](07-an-op-of-your-own.md)

### Part II: Computers that do many things at once

8. [GPUs and the roofline](08-why-gpus.md)
9. [Thinking in parallel: work, span and limits](09-thinking-in-parallel.md)
10. [Threads, subgroups and memory](10-how-a-gpu-runs-code.md)
11. [Talking to a GPU: a Vulkan runtime](11-a-vulkan-runtime.md)
12. [Writing kernels](12-writing-kernels.md)
13. [From a tape to GPU work](13-from-tape-to-gpu-work.md)
14. [Measuring](14-measuring.md)
15. [Fusion: touch memory once](15-fusion.md)
16. [Matrix products: the compute-bound kernel](16-matrix-products.md)

### Part III: Language models

17. [Probability, information and likelihood](17-probability-and-likelihood.md)
18. [Text as numbers](18-text-as-numbers.md)
19. [The transformer](19-the-transformer.md)
20. [Building a transformer from ops](20-building-a-transformer.md)
21. [Training at scale](21-training-at-scale.md)
22. [Generating text](22-generating-text.md)
23. [Modern attention](23-modern-attention.md)
24. [Experts, streams and drafts](24-experts-and-connections.md)
25. [Data](25-data.md)

### Part IV: Post-training: what to do with a trained model

26. [Fine-tuning and distilling a real model](26-distilling-a-real-model.md)
27. [Reinforcement learning](27-reinforcement-learning.md)
28. [Self-distillation: one skill instead of a generalist](28-self-distillation.md)
29. [A System One model](29-a-system-one-model.md)
30. [Smaller changes, smaller numbers: LoRA and quantization](30-lora-and-quantization.md)
31. [Choosing a method, and what is still open](31-choosing-a-method.md)

### Part V: The tools around the work

32. [Lean, for this repository](32-lean.md)
33. [Reproducible environments: Nix and uv](33-nix-and-uv.md)
34. [A map of the repository](34-how-the-repository-fits.md)
35. [Twelve projects, in order](35-whats-next.md)

[Glossary](glossary.md)

## Lean or Python: choose one

The engine exists twice, in Lean and in Python, and the two produce the same
tapes and the same numbers, node for node (every op is checked by both `lake exe
check` and the Python tests). You need only one of them. Each chapter about the
engine starts with links to both versions of what it reads, and every page of
code links to its twin. The programs you write yourself are in Python, except
one in chapter 32, which introduces Lean. If you know neither language, read
the Python.

The rest exists in one language only. The kernels are in GLSL and the Vulkan
runtime in C, shared by both; text generation, reinforcement learning and the
rest of chapters 21 to 31 are in Python. Chapters 25 to 30 take the same ideas
to real models of 0.5B and 0.8B parameters, a size our little engine can't
reach, so they run on PyTorch (and on llama.cpp for a 35B teacher).

## Reading a chapter

Work through the book in order; the chapters lean on each other more than
their titles let on. Chapters 3, 9 and 17 are theory, the mathematics the next
chapters need, gathered in one place.

Many chapters open with a few lines in bold that say what to **Read** (some
chapters call it **Code**), what to **Run**, and what you will **Write**.
Chapters about the engine then link to both of its versions, as described
above. Read the files the chapter names, run its commands, and compare your
numbers with the ones in the text.

A section called *Build it* holds a complete program, with the output I got.
Save it under the name the text gives, in a folder `python/mine/` that you make
yourself (git ignores it, so nothing you write there ever mixes with the
repository's own files). Type the program rather than pasting it, run it, and
then break it on purpose, so that you meet its error messages while you still
know what caused them. Some programs work on a public data set; they download
it the first time and keep it beside themselves, in `python/mine/`.

In a code block, a line that starts with `$` is a command, and the lines after
it are what it printed for me. Run the command (without the `$`) in the folder
the text names, and compare.

Near the end of most chapters come **warm-ups**: P for pen and paper, I for a
few lines in the Python interpreter (`uv run python`, from the `python/`
folder). They have [answers](answers.md). After them come **exercises**, which
are open-ended and have none. Do at least one. When an exercise changes the
engine, `lake exe check`, `uv run --group test pytest` or a benchmark tells you
whether it still works. Most chapters close with **Further reading**: the
original sources, and other texts that cover the same ground.

## Setup

Every command in this book runs inside `nix-shell`, started from the repository
root, so the first thing to install is Nix. From the recipe in `shell.nix`
(chapter 33 explains how), Nix builds a shell that provides glslc (the compiler
for the GPU kernels), the Vulkan loader, Kompute, llama.cpp with Vulkan, and uv
with the right Python. The one thing the shell doesn't provide is Lean. Install
elan, Lean's toolchain installer. The `lake` commands belong to Lake, Lean's
build tool (chapter 32), and the first time you run one in the repository,
elan fetches the version named in the file `lean-toolchain` (v4.38.0-rc2).

The `lake` commands run from the repository root, and the Python ones from the
`python/` folder, where the first `uv run` creates the Python environment, in
`.venv/`. A first run, which needs no GPU:

    nix-shell
    cd python
    uv run --group test pytest

The tests check, among other things, every operation's gradient, and they skip
the GPU checks until there is a GPU runtime to load. What else you need depends
on how far into the book you go:

- Part I needs nothing more: no GPU, and no Lean if you read the Python. Your
  own programs run on the CPU, and so does the first half of
  `examples/perceptron.py` (the tape and its checks); its training half runs on
  a GPU, and needs the setup of the next item.
- The GPU chapters (Part II, and chapters 20, 22 and 27, which run models on
  our engine) need a GPU with a Vulkan driver. Build the C runtime and the
  kernels once, from the root, with `lake build tape_vk spirv` (so from here on
  Python readers need Lean too). `--device` picks the GPU by its number in the
  list that `vulkaninfo --summary` prints (`vulkaninfo` isn't in the shell;
  `nix-shell -p vulkan-tools` provides it), and the tests read the same number
  from `LEANGRAD_DEVICE`. Without a GPU, pick *llvmpipe*, a Vulkan driver that
  runs on the CPU.
- Chapters 25 to 30 run with the `llm` dependency group, and the
  comparisons with PyTorch in chapters 14 to 16 with the `bench` group. Both
  install PyTorch built for AMD's ROCm, from pytorch.org, with about 18 GB of
  ROCm libraries. Chapter 26 also downloads about 25 GB of models into
  `~/.cache/huggingface`.

The [readme](../readme.md) lists the main commands.

I measured the numbers in this book on one machine: an AMD Ryzen AI Max+ 395
with its Radeon 8060S, Mesa 26.1.8 (RADV), PyTorch 2.15 for ROCm 10.0 and
llama.cpp b9190. On other hardware your numbers will differ, the timings above
all, and even GPU results can change in their last digits (chapter 33).
