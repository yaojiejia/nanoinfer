from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from nanoinfer.norm import rms_norm

WEIGHTS_PATH = Path("weights/qwen3-0.6b/model.safetensors")
EPS = 1e-6


def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    norm = Qwen3RMSNorm(weight.shape[0], eps=EPS).to(weight.dtype)
    with torch.no_grad():
        norm.weight.copy_(weight)
        return norm(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_hf(dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 9, 1024, dtype=dtype)
    weight = torch.randn(1024, dtype=dtype)

    ours = rms_norm(x, weight, EPS)
    assert ours.dtype is dtype
    assert torch.equal(ours, reference(x, weight))


def test_matches_hf_on_head_dim():
    torch.manual_seed(0)
    x = torch.randn(1, 16, 9, 128)
    weight = torch.randn(128)

    assert torch.equal(rms_norm(x, weight, EPS), reference(x, weight))


def test_matches_hf_with_checkpoint_weight():
    with safe_open(WEIGHTS_PATH, framework="pt") as f:
        weight = f.get_tensor("model.norm.weight").float()

    torch.manual_seed(0)
    x = torch.randn(1, 9, 1024)

    assert torch.allclose(rms_norm(x, weight, EPS), reference(x, weight), atol=1e-7)


def test_variance_is_computed_in_float32():
    x = torch.full((1, 1, 1024), 300.0, dtype=torch.bfloat16)
    weight = torch.ones(1024, dtype=torch.bfloat16)

    assert rms_norm(x, weight, EPS).float().abs().max() == pytest.approx(1.0, abs=1e-2)
