"""Chapter 30: fine-tune with small matrices beside frozen ones.

Fine-tuning changes a weight matrix W into W + D. LoRA (Hu et al., 2021) bets
that a D of low rank is enough, and trains it as a product of two thin matrices:

    y = x W^T + (alpha / r) (x A^T) B^T         W: [out, in], frozen
                                                A: [r, in], B: [out, r], trained

B starts at zero, so training starts from exactly the original model. Afterwards
the product can be added into W: the merged model has its old shape and speed.
"""

from __future__ import annotations

import math

import torch

# The projections of attention and of the feed-forward layer, as Qwen2.5 names them.
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRA(torch.nn.Module):
    """A frozen linear layer plus a trainable correction of rank r."""

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / r
        like = dict(device=base.weight.device, dtype=torch.float32)
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, **like))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, **like))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # as in the authors' code

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * ((x @ self.A.T) @ self.B.T)


def add(model: torch.nn.Module, r: int, alpha: float) -> None:
    """Freeze every weight, then put a LoRA around each target layer."""
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in TARGETS:
                setattr(parent, name, LoRA(child, r, alpha))


@torch.no_grad()
def merge(model: torch.nn.Module) -> None:
    """Add each correction into its matrix, and take the LoRA layers out again."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRA):
                child.base.weight += child.scale * (child.B @ child.A)
                setattr(parent, name, child.base)
