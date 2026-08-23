# SPDX-License-Identifier: Apache-2.0
"""Collision-safe, re-entrant vLLM plugin registration."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

ARCHITECTURE = "Spark3ForCausalLM"
MODEL_TYPE = "spark3"
MODEL_TARGET = "vllm_spark3.model:Spark3ForCausalLM"
TOOL_PARSER_ALIASES = ("spark", "spark3")
TOOL_PARSER_TARGET = ("vllm_spark3.tool_parser", "Spark3ToolParser")


def _register_tool_parser_aliases() -> None:
    """Register Spark's parser lazily without silently replacing an owner."""

    from vllm.tool_parsers import ToolParserManager

    missing: list[str] = []
    for alias in TOOL_PARSER_ALIASES:
        lazy_owner = ToolParserManager.lazy_parsers.get(alias)
        eager_owner = ToolParserManager.tool_parsers.get(alias)
        if lazy_owner not in (None, TOOL_PARSER_TARGET):
            raise RuntimeError(
                f"tool-parser name {alias!r} is already owned by "
                f"{lazy_owner[0]}.{lazy_owner[1]}"
            )
        if (
            eager_owner is not None
            and (
                eager_owner.__module__,
                eager_owner.__name__,
            )
            != TOOL_PARSER_TARGET
        ):
            owner = f"{eager_owner.__module__}.{eager_owner.__name__}"
            raise RuntimeError(
                f"tool-parser name {alias!r} is already owned by {owner}"
            )
        if lazy_owner is None and eager_owner is None:
            missing.append(alias)

    # Preflight every alias before mutating either one, avoiding partial setup.
    for alias in missing:
        ToolParserManager.register_lazy_module(
            alias,
            TOOL_PARSER_TARGET[0],
            TOOL_PARSER_TARGET[1],
        )


def register() -> None:
    """Register config and model without eagerly importing GPU code.

    General plugins execute in every vLLM process and may be called more than
    once, so both registrations are intentionally idempotent.
    """

    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .config import Spark3Config

    try:
        existing_config = type(AutoConfig.for_model(MODEL_TYPE))
    except ValueError:
        existing_config = None
    if existing_config not in (None, Spark3Config):
        raise RuntimeError(
            f"config model_type {MODEL_TYPE!r} is already "
            f"owned by {existing_config.__module__}.{existing_config.__name__}"
        )

    AutoConfig.register(MODEL_TYPE, Spark3Config, exist_ok=True)

    existing_model = ModelRegistry.models.get(ARCHITECTURE)
    if existing_model is None:
        ModelRegistry.register_model(ARCHITECTURE, MODEL_TARGET)
        logger.info("registered %s from %s", ARCHITECTURE, MODEL_TARGET)
    else:
        registered_target = (
            f"{getattr(existing_model, 'module_name', '')}:"
            f"{getattr(existing_model, 'class_name', '')}"
        )
        if registered_target != MODEL_TARGET:
            raise RuntimeError(
                f"model architecture {ARCHITECTURE!r} is already registered as "
                f"{registered_target or type(existing_model).__name__}"
            )

    _register_tool_parser_aliases()


__all__ = [
    "ARCHITECTURE",
    "MODEL_TARGET",
    "MODEL_TYPE",
    "TOOL_PARSER_ALIASES",
    "TOOL_PARSER_TARGET",
    "register",
]
