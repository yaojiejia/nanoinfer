from pathlib import Path

import pytest
import torch
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.models.qwen3.modeling_qwen3 import rotate_half as hf_rotate_half

from nanoinfer.config import Qwen3Config
from nanoinfer.rope import apply_rope, rope_tables, rotate_half

MODEL_DIR = Path("weights/qwen3-0.6b")
SEQ = 9


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def hf_rotary() -> Qwen3RotaryEmbedding:
    return Qwen3RotaryEmbedding(AutoConfig.from_pretrained(MODEL_DIR))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tables_match_hf(cfg, hf_rotary, dtype):
    position_ids = torch.arange(SEQ).unsqueeze(0)
    marker = torch.empty(1, dtype=dtype)

    cos, sin = rope_tables(position_ids, cfg.head_dim, cfg.rope_theta, dtype)
    hf_cos, hf_sin = hf_rotary(marker, position_ids)

    assert cos.shape == (1, SEQ, cfg.head_dim)
    assert cos.dtype is dtype
    assert torch.equal(cos, hf_cos)
    assert torch.equal(sin, hf_sin)


def test_rotate_half_matches_hf():
    torch.manual_seed(0)
    x = torch.randn(1, 16, SEQ, 128)
    assert torch.equal(rotate_half(x), hf_rotate_half(x))


def test_rotate_half_is_split_not_interleaved():
    x = torch.arange(8, dtype=torch.float32)
    assert torch.equal(rotate_half(x), torch.tensor([-4.0, -5.0, -6.0, -7.0, 0.0, 1.0, 2.0, 3.0]))


def test_apply_rope_matches_hf(cfg, hf_rotary):
    torch.manual_seed(0)
    q = torch.randn(1, cfg.num_attention_heads, SEQ, cfg.head_dim)
    k = torch.randn(1, cfg.num_key_value_heads, SEQ, cfg.head_dim)
    position_ids = torch.arange(SEQ).unsqueeze(0)
    cos, sin = hf_rotary(q, position_ids)

    q_ours, k_ours = apply_rope(q, k, cos, sin)
    q_hf, k_hf = apply_rotary_pos_emb(q, k, cos, sin)

    assert torch.equal(q_ours, q_hf)
    assert torch.equal(k_ours, k_hf)


def test_position_zero_is_identity(cfg):
    torch.manual_seed(0)
    q = torch.randn(1, cfg.num_attention_heads, 1, cfg.head_dim)
    cos, sin = rope_tables(torch.zeros(1, 1, dtype=torch.long), cfg.head_dim, cfg.rope_theta)

    q_rotated, _ = apply_rope(q, q, cos, sin)
    assert torch.equal(q_rotated, q)


def test_theta_is_not_llama_default(cfg):
    cos_qwen, _ = rope_tables(torch.tensor([[1]]), cfg.head_dim, cfg.rope_theta)
    cos_llama, _ = rope_tables(torch.tensor([[1]]), cfg.head_dim, 10_000.0)
    assert not torch.allclose(cos_qwen, cos_llama)
