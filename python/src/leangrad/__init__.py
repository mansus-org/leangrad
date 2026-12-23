"""LeanGrad in Python: the same tape, reverse mode and GPU kernels as the Lean
engine, node for node. The book: docs/README.md.

    tape         Tape, Node: computations as data              (LeanGrad/Tape.lean)
    autodiff     grad: reverse mode as a tape transformation    (LeanGrad/Autodiff.lean)
    cpu          float64 reference interpreter                  (LeanGrad/Cpu.lean)
    gradcheck    central differences, error metrics, test data  (LeanGrad/GradCheck.lean)
    gpu          plans, fusion and Vulkan backends              (LeanGrad/Gpu/)
    transformer  a small language model built from tape ops     (chapter 20)
    infer        generating text: KV cache, fused decode kernel (chapter 22)

Read them in that order: each builds on the ones before.
"""

from .autodiff import grad
from .tape import Node, Tape, Var

__all__ = ["Node", "Tape", "Var", "grad"]
