from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

from nanoinfer.mlp import swiglu_mlp

MODEL_DIR = Path("weights/qwen3-0.6b")


@pytest.fixture(scope="module")
def layer0():
    names = ["gate_proj", "up_proj", "down_proj"]
    with safe_open(MODEL_DIR / "model.safetensors", framework="pt") as f:
        return {n: f.get_tensor(f"model.layers.0.mlp.{n}.weight").float() for n in names}


@pytest.fixture(scope="module")
def hf_mlp(layer0) -> Qwen3MLP:
    mlp = Qwen3MLP(AutoConfig.from_pretrained(MODEL_DIR)).float()
    with torch.no_grad():
        for name, weight in layer0.items():
            getattr(mlp, name).weight.copy_(weight)
    return mlp


def ours(x, layer0):
    return swiglu_mlp(x, layer0["gate_proj"], layer0["up_proj"], layer0["down_proj"])


def test_matches_hf_on_reference_activations(layer0, hf_mlp):
    x = torch.load("reference.pt", weights_only=False)["hidden_states"][1]

    with torch.no_grad():
        assert torch.allclose(ours(x, layer0), hf_mlp(x), atol=1e-6)


def test_matches_hf_on_random_input(layer0, hf_mlp):
    torch.manual_seed(0)
    x = torch.randn(2, 9, 1024)

    with torch.no_grad():
        assert torch.allclose(ours(x, layer0), hf_mlp(x), atol=1e-6)


def test_silu_is_applied_to_gate_not_up(layer0):
    torch.manual_seed(0)
    x = torch.randn(1, 9, 1024)
    swapped = swiglu_mlp(x, layer0["up_proj"], layer0["gate_proj"], layer0["down_proj"])

    assert not torch.allclose(ours(x, layer0), swapped, atol=1e-3)
