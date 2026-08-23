# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hugging Face configuration for Spark3 checkpoints."""

# Adapted from vLLM PR #53373 at 81efe7883f30582696b69f9b9ea93c4819a8c608.
# This copy fixes validation, serialization, and Transformers compatibility.

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from transformers import PretrainedConfig

_ATTENTION_TYPES = frozenset({"full_attention", "sliding_attention"})


class Spark3Config(PretrainedConfig):
    """Configuration consumed by the native out-of-tree Spark3 model."""

    model_type = "spark3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 6656,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        headwise_attn_output_gate: bool = True,
        sliding_window: int = 512,
        vocab_size: int = 131072,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 8192,
        rope_parameters: Mapping[str, Mapping[str, Any]] | None = None,
        layer_types: list[str] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        positive_fields = {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "head_dim": head_dim,
            "sliding_window": sliding_window,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_position_embeddings,
        }
        invalid_fields = [name for name, value in positive_fields.items() if value <= 0]
        if invalid_fields:
            raise ValueError(f"Spark3 fields must be positive: {invalid_fields}")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        if layer_types is None:
            resolved_layer_types = [
                "sliding_attention" if (index + 1) % 4 else "full_attention"
                for index in range(num_hidden_layers)
            ]
        else:
            if len(layer_types) != num_hidden_layers:
                raise ValueError(
                    "layer_types must contain exactly num_hidden_layers entries"
                )
            resolved_layer_types = list(layer_types)

        unsupported_types = sorted(set(resolved_layer_types) - _ATTENTION_TYPES)
        if unsupported_types:
            raise ValueError(f"unsupported Spark3 layer types: {unsupported_types}")

        if rope_parameters is None:
            resolved_rope_parameters: dict[str, dict[str, Any]] = {
                "full_attention": {
                    "rope_theta": 5_000_000.0,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {
                    "rope_theta": 10_000.0,
                    "partial_rotary_factor": 1.0,
                },
            }
        else:
            resolved_rope_parameters = {
                attention_type: dict(parameters)
                for attention_type, parameters in rope_parameters.items()
            }

        missing_rope = sorted(set(resolved_layer_types) - set(resolved_rope_parameters))
        if missing_rope:
            raise ValueError(f"missing RoPE parameters for: {missing_rope}")
        for attention_type in set(resolved_layer_types):
            parameters = resolved_rope_parameters[attention_type]
            if "rope_theta" not in parameters:
                raise ValueError(f"{attention_type} RoPE parameters need rope_theta")
            if float(parameters["rope_theta"]) <= 0:
                raise ValueError(f"{attention_type} rope_theta must be positive")
            partial_factor = float(parameters.get("partial_rotary_factor", 1.0))
            rotary_dim = head_dim * partial_factor
            if not 0 < partial_factor <= 1 or not rotary_dim.is_integer():
                raise ValueError(
                    f"invalid {attention_type} partial_rotary_factor: {partial_factor}"
                )
            if int(rotary_dim) % 2:
                raise ValueError(f"{attention_type} rotary dimension must be even")

        # Transformers 5 normalizes ``rope_parameters`` during ``super()``.
        # Spark3 deliberately has a different RoPE dictionary for each
        # attention type, so assign that validated nested structure afterwards.
        architectures = kwargs.pop("architectures", None)
        if architectures is None:
            architectures = ["Spark3ForCausalLM"]
        super().__init__(
            architectures=list(architectures),
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.headwise_attn_output_gate = headwise_attn_output_gate
        self.sliding_window = sliding_window
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.layer_types = resolved_layer_types
        self.rope_parameters = resolved_rope_parameters
        self.tie_word_embeddings = tie_word_embeddings


__all__ = ["Spark3Config"]
