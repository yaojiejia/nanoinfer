from pathlib import Path

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from nanoinfer.attention import attention, causal_mask, repeat_kv
from nanoinfer.config import Qwen3Config
from nanoinfer.loader import layer_weights, load_weights
from nanoinfer.rope import rope_tables

MODEL_DIR = Path("weights/qwen3-0.6b")


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def weights(cfg) -> dict[str, torch.Tensor]:
    return layer_weights(load_weights(MODEL_DIR / "model.safetensors", cfg), 0)


@pytest.fixture(scope="module")
def hf_attention(weights) -> Qwen3Attention:
    config = AutoConfig.from_pretrained(MODEL_DIR)
    config._attn_implementation = "eager"
    module = Qwen3Attention(config, layer_idx=0).float().eval()
    with torch.no_grad():
        for name, tensor in weights.items():
            if name.startswith("self_attn."):
                module.get_parameter(name.removeprefix("self_attn.")).copy_(tensor)
    return module


@pytest.fixture(scope="module")
def inputs(cfg):
    x = torch.load("reference.pt", weights_only=False)["hidden_states"][0]
    position_ids = torch.arange(x.shape[1]).unsqueeze(0)
    cos, sin = rope_tables(position_ids, cfg.head_dim, cfg.rope_theta)
    mask = causal_mask(x.shape[1], x.dtype, x.device)
    return x, cos, sin, mask


def test_matches_hf(cfg, weights, hf_attention, inputs):
    x, cos, sin, mask = inputs

    ours, probs = attention(x, weights, cfg, cos, sin, mask)
    with torch.no_grad():
        hf_out, hf_probs = hf_attention(x, position_embeddings=(cos, sin), attention_mask=mask)

    assert torch.allclose(ours, hf_out, atol=1e-6)
    assert torch.allclose(probs, hf_probs, atol=1e-7)


def test_probs_are_causal_and_normalised(cfg, weights, inputs):
    x, cos, sin, mask = inputs
    seq_len = x.shape[1]

    _, probs = attention(x, weights, cfg, cos, sin, mask)

    assert probs.shape == (1, cfg.num_attention_heads, seq_len, seq_len)
    assert torch.allclose(probs.sum(-1), torch.ones(1), atol=1e-6)
    future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    assert probs[..., future].abs().max() == 0.0


def test_future_tokens_cannot_affect_earlier_positions(cfg, weights, inputs):
    x, cos, sin, mask = inputs
    perturbed = x.clone()
    perturbed[:, -1] += 10.0

    baseline, _ = attention(x, weights, cfg, cos, sin, mask)
    changed, _ = attention(perturbed, weights, cfg, cos, sin, mask)

    assert torch.equal(baseline[:, :-1], changed[:, :-1])


def test_repeat_kv_interleaves(cfg):
    x = torch.arange(2 * 8 * 3 * 4, dtype=torch.float32).reshape(2, 8, 3, 4)
    expected = torch.repeat_interleave(x, cfg.n_rep, dim=1)

    assert torch.equal(repeat_kv(x, cfg.n_rep), expected)
    assert not torch.equal(repeat_kv(x, cfg.n_rep), x.repeat(1, cfg.n_rep, 1, 1))
