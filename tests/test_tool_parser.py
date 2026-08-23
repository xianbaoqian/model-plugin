# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from openai.types.responses import ToolChoiceFunction
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers import ToolParserManager

from vllm_spark3.registration import TOOL_PARSER_ALIASES, register
from vllm_spark3.tool_parser import Spark3ToolParser


class _Tokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {}


def _tools() -> list[ChatCompletionToolsParam]:
    return [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="set_state",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "count": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "active": {"type": "boolean"},
                        "items": {"type": "array"},
                        "metadata": {"type": "object"},
                        "nullable_count": {"type": ["integer", "null"]},
                        "ambiguous": {
                            "anyOf": [{"type": "integer"}, {"type": "string"}]
                        },
                    },
                },
            )
        ),
        ChatCompletionToolsParam(
            function=FunctionDefinition(name="now", parameters={})
        ),
    ]


def _request(tools=None, tool_choice="auto"):
    request = Mock(spec=ChatCompletionRequest)
    request.tools = _tools() if tools is None else tools
    request.tool_choice = tool_choice
    return request


def _xml(name: str, arguments: list[tuple[str, str]]) -> str:
    pairs = "".join(
        f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
        for key, value in arguments
    )
    return f"<tool_call>{name}{pairs}</tool_call>"


@pytest.fixture
def parser() -> Spark3ToolParser:
    return Spark3ToolParser(_Tokenizer(), tools=_tools())


def test_registered_names_resolve_to_the_plugin_parser(monkeypatch) -> None:
    monkeypatch.setattr(
        ToolParserManager,
        "tool_parsers",
        {
            key: value
            for key, value in ToolParserManager.tool_parsers.items()
            if key not in TOOL_PARSER_ALIASES
        },
    )
    monkeypatch.setattr(
        ToolParserManager,
        "lazy_parsers",
        {
            key: value
            for key, value in ToolParserManager.lazy_parsers.items()
            if key not in TOOL_PARSER_ALIASES
        },
    )

    register()

    assert all(
        ToolParserManager.get_tool_parser(alias) is Spark3ToolParser
        for alias in TOOL_PARSER_ALIASES
    )


def test_nonstream_parses_typed_values_multiple_calls_and_content(parser) -> None:
    text = (
        "before"
        + _xml(
            "set_state",
            [
                ("name", "上海"),
                ("count", "42"),
                ("ratio", "2.5"),
                ("active", "1"),
                ("items", '["a", "b"]'),
                ("metadata", '{"source":"spark"}'),
            ],
        )
        + "middle"
        + _xml("now", [])
        + "after"
    )

    result = parser.extract_tool_calls(text, _request())

    assert result.tools_called
    assert result.content == "beforemiddleafter"
    assert [call.function.name for call in result.tool_calls] == ["set_state", "now"]
    assert json.loads(result.tool_calls[0].function.arguments) == {
        "name": "上海",
        "count": 42,
        "ratio": 2.5,
        "active": True,
        "items": ["a", "b"],
        "metadata": {"source": "spark"},
    }
    assert json.loads(result.tool_calls[1].function.arguments) == {}


def test_null_and_conversion_fallbacks_match_spark3_contract(parser) -> None:
    text = _xml(
        "set_state",
        [
            ("name", "null"),
            ("count", "not-an-int"),
            ("active", "false"),
            ("undeclared", "42"),
        ],
    )

    result = parser.extract_tool_calls(text, _request())

    assert json.loads(result.tool_calls[0].function.arguments) == {
        "name": None,
        "count": "not-an-int",
        "active": False,
        "undeclared": "42",
    }


def test_newlines_between_tags_and_string_whitespace_are_supported(parser) -> None:
    text = (
        "<tool_call>set_state\n"
        "<arg_key> name </arg_key>\n"
        "<arg_value>  value with spaces  </arg_value>\n"
        "</tool_call>"
    )

    result = parser.extract_tool_calls(text, _request())

    assert json.loads(result.tool_calls[0].function.arguments) == {
        "name": "  value with spaces  "
    }


def test_malformed_block_is_content_and_unknown_tool_is_suppressed(parser) -> None:
    malformed = (
        "x<tool_call>set_state<arg_key>count</arg_key>"
        "<arg_value>1</arg_value><arg_key>dangling</arg_key></tool_call>y"
    )
    malformed_result = parser.extract_tool_calls(malformed, _request())
    unknown_result = parser.extract_tool_calls(
        _xml("missing", [("value", "1")]),
        _request(),
    )

    assert malformed_result.tool_calls == []
    assert malformed_result.content == malformed
    assert unknown_result.tool_calls == []
    assert unknown_result.content == _xml("missing", [("value", "1")])


def test_duplicate_keys_are_rejected_instead_of_silently_overwritten(parser) -> None:
    text = _xml("set_state", [("count", "1"), ("count", "2")])

    result = parser.extract_tool_calls(text, _request())

    assert not result.tools_called
    assert result.content == text


def test_schema_conversion_never_changes_values_to_the_wrong_json_type(parser) -> None:
    text = _xml(
        "set_state",
        [
            ("name", " 42 "),
            ("count", "2.5"),
            ("ratio", "9007199254740993"),
            ("active", "2"),
            ("items", "{}"),
            ("metadata", "[]"),
            ("nullable_count", "7"),
            ("ambiguous", "7"),
            ("undeclared", "42"),
        ],
    )

    result = parser.extract_tool_calls(text, _request())

    assert json.loads(result.tool_calls[0].function.arguments) == {
        "name": " 42 ",
        "count": "2.5",
        "ratio": 9_007_199_254_740_993,
        "active": "2",
        "items": "{}",
        "metadata": "[]",
        "nullable_count": 7,
        "ambiguous": "7",
        "undeclared": "42",
    }


@pytest.mark.parametrize("nonfinite", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_numbers_remain_strings(parser, nonfinite) -> None:
    result = parser.extract_tool_calls(
        _xml("set_state", [("ratio", nonfinite)]),
        _request(),
    )

    assert json.loads(result.tool_calls[0].function.arguments) == {"ratio": nonfinite}


@pytest.mark.parametrize(
    ("field", "unsafe_value"),
    [
        ("ratio", "1e5000"),
        ("ratio", "1e999999999"),
        ("ratio", "1e-5000"),
        ("items", "[1e309]"),
        ("metadata", '{"value":1e309}'),
    ],
)
def test_unserializable_or_lossy_numbers_remain_strings(
    parser,
    field,
    unsafe_value,
) -> None:
    result = parser.extract_tool_calls(
        _xml("set_state", [(field, unsafe_value)]),
        _request(),
    )

    assert json.loads(result.tool_calls[0].function.arguments) == {field: unsafe_value}


@pytest.mark.parametrize("tool_choice", ["none", None])
def test_none_or_missing_tools_passes_protocol_text_through(
    parser, tool_choice
) -> None:
    text = "a" + _xml("set_state", [("count", "1")]) + "b"
    request = (
        _request(tool_choice="none") if tool_choice == "none" else _request(tools=[])
    )

    aggregate = parser.extract_tool_calls(text, request)
    stream = parser.extract_tool_calls_streaming(
        "",
        text,
        text,
        [],
        [],
        [],
        request,
    )

    assert not aggregate.tools_called
    assert aggregate.content == text
    assert stream is not None and stream.content == text
    assert not stream.tool_calls


def test_named_chat_choice_only_accepts_the_selected_function(parser) -> None:
    choice = ChatCompletionNamedToolChoiceParam(function={"name": "now"})
    request = _request(tool_choice=choice)
    disallowed = _xml("set_state", [("count", "1")])
    allowed = _xml("now", [])

    result = parser.extract_tool_calls(disallowed + allowed, request)

    assert result.content == disallowed
    assert [call.function.name for call in result.tool_calls] == ["now"]


def test_named_responses_choice_only_accepts_the_selected_function(parser) -> None:
    request = _request(
        tool_choice=ToolChoiceFunction(type="function", name="set_state")
    )
    disallowed = _xml("now", [])

    result = parser.extract_tool_calls(disallowed, request)

    assert not result.tools_called
    assert result.content == disallowed


@pytest.mark.parametrize("selected_name", ["weather", "geo__weather"])
def test_named_responses_namespace_choice_accepts_flattened_model_name(
    selected_name,
) -> None:
    namespace = {
        "type": "namespace",
        "name": "geo",
        "description": "Geography tools",
        "tools": [
            {
                "type": "function",
                "name": "weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
                "strict": True,
            }
        ],
    }
    request = ResponsesRequest(
        input="weather",
        tools=[namespace],
        tool_choice={"type": "function", "name": selected_name},
    )
    parser = Spark3ToolParser(_Tokenizer(), tools=request.tools)

    result = parser.extract_tool_calls(
        _xml("geo__weather", [("city", "Shanghai")]),
        request,
    )

    assert result.tools_called
    assert result.tool_calls[0].function.name == "geo__weather"
    assert json.loads(result.tool_calls[0].function.arguments) == {"city": "Shanghai"}

    streaming_parser = Spark3ToolParser(_Tokenizer(), tools=request.tools)
    xml = _xml("geo__weather", [("city", "Shanghai")])
    delta = streaming_parser.extract_tool_calls_streaming(
        "",
        xml,
        xml,
        [],
        [],
        [],
        request,
    )
    assert delta is not None
    assert delta.tool_calls[0].function.name == "geo__weather"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("metadata", '{"key":1,"key":2}'),
        ("items", '[{"key":1,"key":2}]'),
    ],
)
def test_nested_duplicate_json_keys_reject_the_whole_call(parser, field, value) -> None:
    text = _xml("set_state", [(field, value)])
    result = parser.extract_tool_calls(text, _request())

    assert not result.tools_called
    assert result.content == text


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "set_state"}},
    ],
)
def test_adjust_request_rejects_chat_format_for_forced_native_xml(
    parser, tool_choice
) -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "set it"}],
            "tools": [tool.model_dump() for tool in _tools()],
            "tool_choice": tool_choice,
            "response_format": {"type": "json_object"},
        }
    )
    request.structured_outputs = StructuredOutputsParams(json_object=True)

    with pytest.raises(VLLMValidationError, match="cannot be combined"):
        parser.adjust_request(request)


def test_adjust_request_clears_chat_structured_outputs_for_native_xml(parser) -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "set it"}],
            "tools": [tool.model_dump() for tool in _tools()],
            "tool_choice": "required",
        }
    )
    request.structured_outputs = StructuredOutputsParams(json_object=True)

    adjusted = parser.adjust_request(request)

    assert adjusted is request
    assert request.structured_outputs is None
    assert request.extract_structured_outputs() is None
    assert request.skip_special_tokens is False


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "name": "set_state"}],
)
def test_adjust_request_clears_responses_format_but_preserves_verbosity(
    tool_choice,
) -> None:
    request = ResponsesRequest(
        input="set it",
        tools=[
            {
                "type": "function",
                "name": "set_state",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        tool_choice=tool_choice,
        text={
            "format": {
                "type": "json_schema",
                "name": "answer",
                "schema": {"type": "object"},
            },
            "verbosity": "low",
        },
    )
    request.structured_outputs = StructuredOutputsParams(json_object=True)
    parser = Spark3ToolParser(_Tokenizer(), tools=request.tools)

    adjusted = parser.adjust_request(request)

    assert adjusted is request
    assert request.structured_outputs is None
    assert request.text is not None
    assert request.text.format is None
    assert request.text.verbosity == "low"
    assert request.extract_structured_outputs() is None
    assert request.skip_special_tokens is False


def test_adjust_request_keeps_explicit_format_for_auto_choice(parser) -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "answer or call"}],
            "tools": [tool.model_dump() for tool in _tools()],
            "tool_choice": "auto",
            "response_format": {"type": "json_object"},
        }
    )

    parser.adjust_request(request)

    assert request.response_format is not None
    structured = request.extract_structured_outputs()
    assert structured is not None and structured.json_object


def test_character_by_character_stream_matches_nonstream(parser) -> None:
    text = (
        "answer:"
        + _xml("set_state", [("count", "42"), ("active", "0")])
        + _xml("now", [])
        + "done"
    )
    normal_parts: list[str] = []
    calls = []
    current = ""

    for character in text:
        previous = current
        current += character
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=current,
            delta_text=character,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=_request(),
        )
        if delta is not None:
            normal_parts.append(delta.content or "")
            calls.extend(delta.tool_calls or [])
    final = parser.finish_streaming()
    if final is not None:
        normal_parts.append(final.content or "")
        calls.extend(final.tool_calls or [])

    assert "".join(normal_parts) == "answer:done"
    assert [call.index for call in calls] == [0, 1]
    assert json.loads(calls[0].function.arguments) == {
        "count": 42,
        "active": False,
    }
    assert json.loads(calls[1].function.arguments) == {}
    assert parser.prev_tool_call_arr == [
        {"name": "set_state", "arguments": {"count": 42, "active": False}},
        {"name": "now", "arguments": {}},
    ]


def test_streaming_is_correct_at_every_two_chunk_boundary() -> None:
    text = "before" + _xml("set_state", [("count", "42")]) + "after"

    for split in range(len(text) + 1):
        parser = Spark3ToolParser(_Tokenizer(), tools=_tools())
        request = _request()
        content: list[str] = []
        calls = []
        current = ""
        for chunk in (text[:split], text[split:]):
            previous = current
            current += chunk
            delta = parser.extract_tool_calls_streaming(
                previous,
                current,
                chunk,
                [],
                [],
                [],
                request,
            )
            if delta is not None:
                content.append(delta.content or "")
                calls.extend(delta.tool_calls or [])
        final = parser.finish_streaming()
        if final is not None:
            content.append(final.content or "")
            calls.extend(final.tool_calls or [])

        assert "".join(content) == "beforeafter", split
        assert len(calls) == 1, split
        assert calls[0].function.name == "set_state", split
        assert json.loads(calls[0].function.arguments) == {"count": 42}, split


def test_stream_finish_releases_partial_marker_but_drops_truncated_call() -> None:
    partial_marker = Spark3ToolParser(_Tokenizer(), tools=_tools())
    delta = partial_marker.extract_tool_calls_streaming(
        "",
        "plain<tool_",
        "plain<tool_",
        [],
        [],
        [],
        _request(),
    )
    assert delta is not None and delta.content == "plain"
    assert partial_marker.finish_streaming().content == "<tool_"

    truncated = Spark3ToolParser(_Tokenizer(), tools=_tools())
    delta = truncated.extract_tool_calls_streaming(
        "",
        "plain<tool_call>set_state<arg_key>count</arg_key>",
        "plain<tool_call>set_state<arg_key>count</arg_key>",
        [],
        [],
        [],
        _request(),
    )
    assert delta is not None and delta.content == "plain"
    assert truncated.finish_streaming() is None
