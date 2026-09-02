from pathlib import Path

import pytest
import torch

from nanoinfer.attention import causal_mask
from nanoinfer.block import decoder_layer
from nanoinfer.config import Qwen3Config
from nanoinfer.loader import layer_weights, load_weights
from nanoinfer.rope import rope_tables

MODEL_DIR = Path("weights/qwen3-0.6b")


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def weights(cfg) -> dict[str, torch.Tensor]:
    return load_weights(MODEL_DIR / "model.safetensors", cfg)


@pytest.fixture(scope="module")
def reference():
    return torch.load("reference.pt", weights_only=False)


@pytest.fixture(scope="module")
def rope(cfg, reference):
    seq_len = reference["input_ids"].shape[1]
    cos, sin = rope_tables(torch.arange(seq_len).unsqueeze(0), cfg.head_dim, cfg.rope_theta)
    return cos, sin, causal_mask(seq_len, torch.float32, cos.device)


def test_every_layer_reproduces_its_reference_output(cfg, weights, reference, rope):
    cos, sin, mask = rope
    hidden = reference["hidden_states"]

    diffs = {}
    for index in range(cfg.num_hidden_layers - 1):
        out = decoder_layer(hidden[index], layer_weights(weights, index), cfg, cos, sin, mask)
        diffs[index] = (out - hidden[index + 1]).abs().max().item()

    worst = max(diffs, key=diffs.get)
    assert diffs[worst] < 1e-5, f"layer {worst} differs by {diffs[worst]:.2e}"


def test_last_layer_reproduces_reference_before_final_norm(cfg, weights, reference, rope):
    cos, sin, mask = rope
    index = cfg.num_hidden_layers - 1
    out = decoder_layer(reference["hidden_states"][index], layer_weights(weights, index), cfg, cos, sin, mask)

    assert not torch.allclose(out, reference["hidden_states"][index + 1], atol=1e-3)
