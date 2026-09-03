from pathlib import Path

import pytest
import torch

from nanoinfer.config import Qwen3Config
from nanoinfer.loader import load_weights
from nanoinfer.model import forward

MODEL_DIR = Path("weights/qwen3-0.6b")


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def reference():
    return torch.load("reference.pt", weights_only=False)


@pytest.fixture(scope="module")
def output(cfg, reference):
    weights = load_weights(MODEL_DIR / "model.safetensors", cfg)
    return forward(reference["input_ids"], weights, cfg)


def test_hidden_states_match_reference(output, reference):
    logits, hidden = output
    expected = reference["hidden_states"]
    assert len(hidden) == len(expected)

    diffs = [(ours - theirs).abs().max().item() for ours, theirs in zip(hidden, expected)]
    worst = max(range(len(diffs)), key=lambda i: diffs[i])
    assert diffs[worst] < 1e-4, f"hidden state {worst} differs by {diffs[worst]:.2e}"


def test_logits_match_reference(output, reference):
    logits, _ = output
    assert logits.shape == reference["logits"].shape
    assert (logits - reference["logits"]).abs().max() < 1e-4


def test_argmax_matches_at_every_position(output, reference):
    logits, _ = output
    assert torch.equal(logits.argmax(-1), reference["logits"].argmax(-1))


def test_top10_sets_match_at_every_position(output, reference):
    logits, _ = output
    ours = logits.topk(10, dim=-1).indices
    theirs = reference["logits"].topk(10, dim=-1).indices

    for position in range(ours.shape[1]):
        assert set(ours[0, position].tolist()) == set(theirs[0, position].tolist())


def test_greedy_next_token(output, reference):
    logits, _ = output
    assert logits[0, -1].argmax().item() == reference["logits"][0, -1].argmax().item()


@pytest.fixture(scope="module")
def output_bf16(cfg, reference):
    weights = load_weights(MODEL_DIR / "model.safetensors", cfg, dtype=torch.bfloat16)
    return forward(reference["input_ids"], weights, cfg)


def test_bf16_stays_bf16(output_bf16):
    logits, hidden = output_bf16
    assert logits.dtype is torch.bfloat16
    assert all(h.dtype is torch.bfloat16 for h in hidden)


def test_bf16_argmax_matches_reference(output_bf16, reference):
    logits, _ = output_bf16
    assert torch.equal(logits.float().argmax(-1), reference["logits"].argmax(-1))
