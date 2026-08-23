# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoConfig

from vllm_spark3.config import Spark3Config
from vllm_spark3.registration import ARCHITECTURE, register


def test_defaults_define_the_spark3_attention_schedule() -> None:
    config = Spark3Config()

    assert config.architectures == [ARCHITECTURE]
    assert config.tie_word_embeddings is False
    assert len(config.layer_types) == 28
    assert all(
        layer_type
        == ("full_attention" if (index + 1) % 4 == 0 else "sliding_attention")
        for index, layer_type in enumerate(config.layer_types)
    )
    assert config.rope_parameters == {
        "full_attention": {
            "rope_theta": 5_000_000.0,
            "partial_rotary_factor": 0.25,
        },
        "sliding_attention": {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 1.0,
        },
    }


def test_config_serialization_round_trip_preserves_nested_rope() -> None:
    original = Spark3Config(
        vocab_size=321,
        num_hidden_layers=4,
        tie_word_embeddings=True,
    )

    restored = Spark3Config.from_dict(original.to_dict())

    assert restored.architectures == [ARCHITECTURE]
    assert restored.vocab_size == 321
    assert restored.tie_word_embeddings is True
    assert restored.layer_types == original.layer_types
    assert restored.rope_parameters == original.rope_parameters
    assert set(restored.rope_parameters) == {
        "full_attention",
        "sliding_attention",
    }


def test_auto_config_loads_the_spark3_dummy_fixture() -> None:
    register()
    model_dir = Path(__file__).resolve().parents[1] / "spark3_dummy_model"

    config = AutoConfig.from_pretrained(model_dir)
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    assert isinstance(config, Spark3Config)
    assert config.architectures == [ARCHITECTURE]
    assert config.layer_types == raw["layer_types"]
    assert config.rope_parameters == raw["rope_parameters"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"hidden_size": 0}, "must be positive"),
        (
            {"num_attention_heads": 6, "num_key_value_heads": 4},
            "must be divisible",
        ),
        (
            {"num_hidden_layers": 2, "layer_types": ["full_attention"]},
            "exactly num_hidden_layers",
        ),
        (
            {
                "num_hidden_layers": 1,
                "layer_types": ["linear_attention"],
            },
            "unsupported",
        ),
        (
            {
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rope_parameters": {"sliding_attention": {"rope_theta": 10_000.0}},
            },
            "missing RoPE",
        ),
        (
            {
                "head_dim": 12,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "rope_parameters": {
                    "full_attention": {
                        "rope_theta": 10_000.0,
                        "partial_rotary_factor": 0.25,
                    }
                },
            },
            "rotary dimension must be even",
        ),
    ],
)
def test_config_rejects_invalid_contracts(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        Spark3Config(**overrides)
