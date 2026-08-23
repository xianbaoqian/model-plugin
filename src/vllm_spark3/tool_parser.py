# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spark3 XML tool-call parser.

Adapted from vLLM PR #53373 at
81efe7883f30582696b69f9b9ea93c4819a8c608. Unlike the superficially similar
GLM-4.7 format, Spark3 converts values according to each tool's JSON Schema.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import regex as re
from openai.types.responses import NamespaceTool, ToolChoiceFunction
from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser
from vllm.tool_parsers.utils import (
    find_tool_name,
    find_tool_properties,
    flat_namespace_tool_name,
    partial_tag_overlap,
)

TOOL_CALL_BEGIN = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
ARG_KEY_BEGIN = "<arg_key>"
ARG_KEY_END = "</arg_key>"
ARG_VALUE_BEGIN = "<arg_value>"
ARG_VALUE_END = "</arg_value>"

ARG_PAIR_PATTERN = re.compile(
    rf"{re.escape(ARG_KEY_BEGIN)}(.*?){re.escape(ARG_KEY_END)}\s*"
    rf"{re.escape(ARG_VALUE_BEGIN)}(.*?){re.escape(ARG_VALUE_END)}",
    re.DOTALL,
)

# Keep Decimal-to-int conversion bounded before allocating the integer. This is
# below CPython's default 4,300-digit int-to-string limit and still far beyond
# any practical tool argument.
_MAX_JSON_INTEGER_DIGITS = 4096
_INVALID_ARGUMENT = object()


class _DuplicateJSONKeyError(ValueError):
    pass


@dataclass(frozen=True)
class _Spark3ToolCall:
    name: str
    arguments: dict[str, Any]

    def arguments_json(self) -> str:
        return json.dumps(
            self.arguments,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


def _get_param_type(
    tools: list[Tool] | None,
    function_name: str,
    param_name: str,
) -> str:
    """Return a parameter's declared JSON Schema type, or ``string``."""

    definition = find_tool_properties(tools, function_name).get(param_name)
    if not isinstance(definition, dict):
        return "string"

    candidates: list[str] = []
    param_type = definition.get("type")
    if isinstance(param_type, str):
        candidates.append(param_type)
    elif isinstance(param_type, list):
        candidates.extend(item for item in param_type if isinstance(item, str))

    for union_key in ("anyOf", "oneOf"):
        union = definition.get(union_key)
        if not isinstance(union, list):
            continue
        for option in union:
            if isinstance(option, dict) and isinstance(option.get("type"), str):
                candidates.append(option["type"])

    concrete = {
        candidate.lower() for candidate in candidates if candidate.lower() != "null"
    }
    if len(concrete) == 1:
        return concrete.pop()
    return "string"


def _convert_value(value: str, param_type: str) -> Any:
    """Convert XML text according to Spark3's schema-aware value contract."""

    if value.lower() == "null":
        return None

    normalized_type = param_type.lower()
    if normalized_type in {"string", "str", "text"}:
        return value
    if normalized_type in {"integer", "int"}:
        try:
            result = int(value)
        except ValueError:
            return value
        return result if _is_json_serializable(result) else value
    if normalized_type in {"number", "float"}:
        try:
            number = Decimal(value)
        except InvalidOperation:
            return value
        if not number.is_finite():
            return value
        if number and number.adjusted() >= _MAX_JSON_INTEGER_DIGITS:
            return value
        if number == number.to_integral_value():
            result = int(number)
            return result if _is_json_serializable(result) else value
        result = float(number)
        if result in {float("inf"), float("-inf")}:
            return value
        if result == 0.0 and number != 0:
            return value
        return result
    if normalized_type in {"boolean", "bool"}:
        normalized_value = value.strip().lower()
        if normalized_value not in {"true", "1", "false", "0"}:
            return value
        return normalized_value in {"true", "1"}
    if normalized_type not in {"array", "object"}:
        return value

    try:
        parsed = json.loads(
            value,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except _DuplicateJSONKeyError:
        return _INVALID_ARGUMENT
    except (TypeError, ValueError, json.JSONDecodeError):
        return value
    if normalized_type == "array" and isinstance(parsed, list):
        return parsed if _is_json_serializable(parsed) else value
    if normalized_type == "object" and isinstance(parsed, dict):
        return parsed if _is_json_serializable(parsed) else value
    return value


def _reject_json_constant(constant: str) -> None:
    raise ValueError(f"invalid JSON constant: {constant}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _is_json_serializable(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (OverflowError, TypeError, ValueError):
        return False
    return True


def _parse_tool_call_xml(
    tool_xml: str,
    tools: list[Tool] | None,
    required_name: str | None = None,
) -> _Spark3ToolCall | None:
    if not tool_xml.startswith(TOOL_CALL_BEGIN) or not tool_xml.endswith(TOOL_CALL_END):
        return None

    body = tool_xml[len(TOOL_CALL_BEGIN) : -len(TOOL_CALL_END)]
    first_arg = body.find(ARG_KEY_BEGIN)
    function_name = (body if first_arg < 0 else body[:first_arg]).strip()
    if not function_name:
        return None
    if tools and not find_tool_name(tools, function_name):
        return None
    if required_name is not None and function_name != required_name:
        return None

    arguments: dict[str, Any] = {}
    if first_arg < 0:
        return _Spark3ToolCall(name=function_name, arguments=arguments)

    arguments_xml = body[first_arg:]
    cursor = 0
    for match in ARG_PAIR_PATTERN.finditer(arguments_xml):
        if arguments_xml[cursor : match.start()].strip():
            return None
        key = match.group(1).strip()
        if not key or key in arguments:
            return None
        converted = _convert_value(
            match.group(2),
            _get_param_type(tools, function_name, key),
        )
        if converted is _INVALID_ARGUMENT:
            return None
        arguments[key] = converted
        cursor = match.end()
    if arguments_xml[cursor:].strip():
        return None

    return _Spark3ToolCall(name=function_name, arguments=arguments)


def _required_tool_name(
    request: ChatCompletionRequest | ResponsesRequest,
    tools: list[Tool] | None,
) -> str | None:
    choice = request.tool_choice
    if isinstance(choice, ChatCompletionNamedToolChoiceParam):
        return choice.function.name
    if isinstance(choice, ToolChoiceFunction):
        selected_name = choice.name
        if find_tool_name(tools, selected_name):
            return selected_name

        # The Responses API accepts a bare member name for a namespace tool,
        # while model output and vLLM's parser utilities use ``ns__member``.
        # Match core's deterministic request-order fallback for duplicate bare
        # names; callers can select a later one with its explicit flat name.
        for tool in tools or []:
            if not isinstance(tool, NamespaceTool):
                continue
            for namespaced_tool in tool.tools:
                if (
                    namespaced_tool.type == "function"
                    and namespaced_tool.name == selected_name
                ):
                    return flat_namespace_tool_name(tool.name, selected_name)
        return selected_name
    return None


def _clear_structured_output_constraints(
    request: ChatCompletionRequest | ResponsesRequest,
) -> None:
    """Remove JSON constraints that conflict with Spark3's native XML calls."""

    request.structured_outputs = None
    if isinstance(request, ResponsesRequest) and request.text is not None:
        request.text = request.text.model_copy(update={"format": None})


class Spark3ToolParser(ToolParser):
    """Parse Spark3's XML key/value function-call format."""

    supports_required_and_named = False
    engine_based_streaming = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self.tool_call_start_token = TOOL_CALL_BEGIN
        self.tool_call_end_token = TOOL_CALL_END
        self._buffer = ""

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        if request.tools:
            tool_choice = request.tool_choice
            if tool_choice == "required" or isinstance(
                tool_choice,
                (ChatCompletionNamedToolChoiceParam, ToolChoiceFunction),
            ):
                if (
                    isinstance(request, ChatCompletionRequest)
                    and request.response_format is not None
                ):
                    # Request rendering precedes parser adjustment, and some
                    # renderers consume response_format. Silently clearing it
                    # here could leave an already-rendered instruction behind.
                    raise VLLMValidationError(
                        "Spark3 forced tool choice cannot be combined with "
                        "response_format; remove response_format or use "
                        "tool_choice='auto'.",
                        parameter="response_format",
                        value=request.response_format,
                    )
                _clear_structured_output_constraints(request)
                request.skip_special_tokens = False
                return request

        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    def _append_tool_call(
        self,
        parsed: _Spark3ToolCall,
        tool_index: int,
        calls: list[DeltaToolCall] | list[ToolCall],
        *,
        is_streaming: bool,
    ) -> None:
        arguments_json = parsed.arguments_json()
        if is_streaming:
            self.prev_tool_call_arr.append(
                {"name": parsed.name, "arguments": parsed.arguments}
            )
            self.streamed_args_for_tool.append(arguments_json)
            calls.append(
                DeltaToolCall(
                    index=tool_index,
                    id=make_tool_call_id(),
                    type="function",
                    function=DeltaFunctionCall(
                        name=parsed.name,
                        arguments=arguments_json,
                    ),
                )
            )
            return

        calls.append(
            ToolCall(
                id=make_tool_call_id(),
                type="function",
                function=FunctionCall(
                    name=parsed.name,
                    arguments=arguments_json,
                ),
            )
        )

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ExtractedToolCallInformation:
        tools = request.tools
        if not tools or request.tool_choice == "none":
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=model_output or None,
            )
        required_name = _required_tool_name(request, tools)

        calls: list[ToolCall] = []
        normal_parts: list[str] = []
        cursor = 0

        while cursor < len(model_output):
            start = model_output.find(TOOL_CALL_BEGIN, cursor)
            if start < 0:
                if tail := model_output[cursor:]:
                    normal_parts.append(tail)
                break

            if prefix := model_output[cursor:start]:
                normal_parts.append(prefix)
            end = model_output.find(TOOL_CALL_END, start + len(TOOL_CALL_BEGIN))
            if end < 0:
                normal_parts.append(model_output[start:])
                break

            end += len(TOOL_CALL_END)
            raw_tool_call = model_output[start:end]
            parsed = _parse_tool_call_xml(raw_tool_call, tools, required_name)
            if parsed is None:
                normal_parts.append(raw_tool_call)
            else:
                self._append_tool_call(
                    parsed,
                    len(calls),
                    calls,
                    is_streaming=False,
                )
            cursor = end

        return ExtractedToolCallInformation(
            tools_called=bool(calls),
            tool_calls=calls,
            content="".join(normal_parts) if normal_parts else None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> DeltaMessage | None:
        del previous_text, current_text, previous_token_ids, current_token_ids
        del delta_token_ids

        tools = request.tools
        if not tools or request.tool_choice == "none":
            return DeltaMessage(content=delta_text or None)
        required_name = _required_tool_name(request, tools)

        self._buffer += delta_text
        normal_parts: list[str] = []
        tool_calls: list[DeltaToolCall] = []

        while self._buffer:
            start = self._buffer.find(TOOL_CALL_BEGIN)
            if start < 0:
                keep = partial_tag_overlap(self._buffer, TOOL_CALL_BEGIN)
                if keep:
                    normal_parts.append(self._buffer[:-keep])
                    self._buffer = self._buffer[-keep:]
                else:
                    normal_parts.append(self._buffer)
                    self._buffer = ""
                break

            if start > 0:
                normal_parts.append(self._buffer[:start])
                self._buffer = self._buffer[start:]

            end = self._buffer.find(TOOL_CALL_END, len(TOOL_CALL_BEGIN))
            if end < 0:
                break

            end += len(TOOL_CALL_END)
            raw_tool_call = self._buffer[:end]
            self._buffer = self._buffer[end:]
            parsed = _parse_tool_call_xml(raw_tool_call, tools, required_name)
            if parsed is None:
                normal_parts.append(raw_tool_call)
                continue

            self.current_tool_id += 1
            self._append_tool_call(
                parsed,
                self.current_tool_id,
                tool_calls,
                is_streaming=True,
            )

        content = "".join(normal_parts)
        if not content and not tool_calls:
            return None
        return DeltaMessage(content=content or None, tool_calls=tool_calls)

    def finish_streaming(self) -> DeltaMessage | None:
        pending = self._buffer
        self._buffer = ""
        if TOOL_CALL_BEGIN in pending:
            pending = pending[: pending.find(TOOL_CALL_BEGIN)]
        if not pending:
            return None
        return DeltaMessage(content=pending)


__all__ = ["Spark3ToolParser"]
