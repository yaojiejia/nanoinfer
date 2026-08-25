import dataclasses
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from nanoinfer.config import Qwen3Config
from nanoinfer.loader import expected_keys, expected_shapes, load_weights

MODEL_DIR = Path("weights/qwen3-0.6b")
WEIGHTS_PATH = MODEL_DIR / "model.safetensors"


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def weights(cfg) -> dict[str, torch.Tensor]:
    return load_weights(WEIGHTS_PATH, cfg)


def test_expected_keys_match_file(cfg):
    with safe_open(WEIGHTS_PATH, framework="pt") as f:
        assert set(f.keys()) == expected_keys(cfg)


def test_shapes_match_file(cfg, weights):
    shapes = expected_shapes(cfg)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (2048, 1024)
    assert shapes["model.layers.0.self_attn.o_proj.weight"] == (1024, 2048)
    assert shapes["model.layers.0.self_attn.q_norm.weight"] == (128,)
    for name, tensor in weights.items():
        assert tuple(tensor.shape) == shapes[name]


def test_tied_head_is_dropped(cfg, weights):
    assert "lm_head.weight" in expected_keys(cfg)
    assert "lm_head.weight" not in weights
    assert len(weights) == len(expected_keys(cfg)) - 1


def test_dtype_is_applied(cfg, weights):
    assert all(t.dtype is torch.float32 for t in weights.values())
    bf16 = load_weights(WEIGHTS_PATH, cfg, dtype=torch.bfloat16)
    assert all(t.dtype is torch.bfloat16 for t in bf16.values())


def test_wrong_shape_raises(cfg):
    bad = dataclasses.replace(cfg, head_dim=64)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_weights(WEIGHTS_PATH, bad)


def test_wrong_key_set_raises(cfg):
    bad = dataclasses.replace(cfg, num_hidden_layers=24)
    with pytest.raises(ValueError, match="key set mismatch"):
        load_weights(WEIGHTS_PATH, bad)
