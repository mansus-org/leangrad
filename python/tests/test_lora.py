"""LoRA on a small model: where it starts, what it trains, and merging."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # only in the groups bench and llm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
import lora  # noqa: E402


class Block(torch.nn.Module):
    """Two layers LoRA targets, and one it leaves alone."""

    def __init__(self) -> None:
        super().__init__()
        self.up_proj = torch.nn.Linear(12, 20, bias=False)
        self.down_proj = torch.nn.Linear(20, 12, bias=False)
        self.head = torch.nn.Linear(12, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.down_proj(torch.tanh(self.up_proj(x))))


def trained(model: torch.nn.Module, x: torch.Tensor) -> None:
    """A few steps toward random targets."""
    y = torch.randn(len(x), 5)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
    for _ in range(20):
        optimizer.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        optimizer.step()


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model, x = Block(), torch.randn(16, 12)
    before = model(x).detach()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    lora.add(model, r=4, alpha=8)
    return model, x, before, weights


def test_starts_as_the_original_model(setup):
    model, x, before, _ = setup
    assert torch.equal(model(x), before)


def test_trains_only_a_and_b(setup):
    model, x, before, weights = setup
    trained(model, x)
    assert (model(x) - before).abs().max() > 0.1
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names == {"up_proj.A", "up_proj.B", "down_proj.A", "down_proj.B"}
    assert torch.equal(model.up_proj.base.weight, weights["up_proj.weight"])
    assert torch.equal(model.head.weight, weights["head.weight"])


def test_merging_keeps_the_outputs_and_the_rank(setup):
    model, x, _, weights = setup
    trained(model, x)
    y = model(x).detach()
    lora.merge(model)
    assert torch.allclose(model(x), y, atol=1e-5)
    assert model.state_dict().keys() == weights.keys()
    change = model.up_proj.weight.detach() - weights["up_proj.weight"]
    assert torch.linalg.matrix_rank(change, atol=1e-5) == 4
