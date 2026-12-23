# The LeanGrad Book

### Machine learning and GPU computing, from first principles

This book explains everything in this repository, assuming only that you can
program. No calculus beyond "slope of a line", no GPU experience, no Lean. It
goes from "what is a gradient, as a program" to a fused GPU kernel that beats
PyTorch, to distilling a 35B mixture-of-experts model into a 0.8B one, training a
model with a program for a judge, and turning a chat model into one that decides.

**You write code all the way through.** In Part I you build an autodiff engine
in small files of your own, then read the real one and add an operation to it.
In Part II you give that operation a GPU kernel and teach the compiler to fuse
it. In Part III you build a tokenizer, attention, a model that learns to copy,
Adam, a cache and a reinforcement learner before opening the full-size
versions, and small working copies of the parts inside DeepSeek-V4 and
LongCat-2.0. Chapters with a section called *Build it* have a complete program in
them, with the output we got. Type it, run it, and break it.

Work through it in order. For each chapter, read the files it names, run the
commands, and compare your numbers with the ones in the text. Then do at least
one exercise. When one changes the engine, `lake exe check`, `uv run --group test
pytest` or a benchmark tells you whether it still works. Chapters 3, 9 and 17 are theory: the mathematics
the next chapters lean on, in one place.

**How this book was checked.** In December 2026, its factual claims were
checked twice. Claims about the code were checked in the code and by running it, and measured
numbers against the raw output of their runs (medians where runs vary). Facts
about hardware, models and tools were checked against the vendor's or project's
documentation and a second source, such as the GPU driver or a model's
configuration file. Statements from the literature were checked against the
original papers, each one resolved through arXiv or Crossref. The programs you
type were run again from the finished text. The full record is in [How this book was checked](verification.md).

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

8. [Why GPUs](08-why-gpus.md)
9. [Thinking in parallel: work, span and limits](09-thinking-in-parallel.md)
10. [How a GPU runs your code](10-how-a-gpu-runs-code.md)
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
25. [Reinforcement learning](25-reinforcement-learning.md)
26. [Data](26-data.md)
27. [Fine-tuning and distilling a real model](27-distilling-a-real-model.md)
28. [Rewards a program can check](28-verifiable-rewards.md)
29. [A System One model](29-a-system-one-model.md)
30. [Smaller changes, smaller numbers: LoRA and quantization](30-lora-and-quantization.md)

### Part IV: The tools around the work

31. [Lean, for this repository](31-lean.md)
32. [Reproducible environments: Nix and uv](32-nix-and-uv.md)
33. [How the repository fits together](33-how-the-repository-fits.md)
34. [What's next, in order](34-whats-next.md)

[Glossary](glossary.md)

## Lean or Python: choose one

The engine exists twice, in Lean and in Python, and the two produce the same
tapes and numbers node for node (every op is checked by both `lake exe check`
and the Python tests). You need only one of them. Each chapter about the engine
starts with links to both versions of what it reads, and every page of code
links to its twin. The programs you write yourself are in Python, except one in
chapter 31, which introduces Lean. If you know neither, read the Python.

The rest exists in one language: the kernels are in GLSL and the Vulkan runtime
in C, shared by both; text generation, reinforcement learning and the rest
of chapters 21 to 30 are in Python. Chapters 26 to 30 use PyTorch on real models of
0.5B and 0.8B parameters (and llama.cpp for a 35B teacher): the same ideas at a
scale our engine can't reach.

## Setup

Everything runs inside `nix-shell` (from the repository root). It provides
glslc, the Vulkan loader, Kompute, llama.cpp with Vulkan, and uv with the
right Python. The Python commands in this book run from the `python/` folder,
the `lake` ones from the root. Part I needs no GPU. See the
[readme](../readme.md) for the commands.

Most chapters end with **warm-ups**, for pen and paper or for a few lines in the
Python interpreter, with [answers](answers.md), and then with open-ended
**exercises**, which have none.
