# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import CompilationMode, VllmConfig
from vllm.model_executor.models.interfaces import SupportsPP, SupportsQuant
from vllm.model_executor.models.utils import PPMissingLayer

import vllm_spark3.model as model_module
from vllm_spark3.config import Spark3Config
from vllm_spark3.model import (
    Spark3Attention,
    Spark3DecoderLayer,
    Spark3ForCausalLM,
)


class _Pipeline:
    def __init__(self, *, first: bool, last: bool) -> None:
        self.is_first_rank = first
        self.is_last_rank = last


def _copy_weight(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    assert param.shape == loaded_weight.shape
    param.data.copy_(loaded_weight)


class _Linear(nn.Module):
    def __init__(self, input_size: int, output_size: int, *, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(output_size, input_size))
        self.weight.weight_loader = _copy_weight
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
            self.bias.weight_loader = _copy_weight
        else:
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor):
        return F.linear(hidden_states, self.weight, self.bias), None


class _ColumnParallelLinear(_Linear):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        bias: bool,
        **_kwargs,
    ) -> None:
        super().__init__(input_size, output_size, bias=bias)


class _PackedLinear(_Linear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        shard_ids: list[str | int],
        bias: bool,
    ) -> None:
        super().__init__(input_size, sum(output_sizes), bias=bias)
        self._shards = dict(zip(shard_ids, output_sizes, strict=True))
        self.weight.weight_loader = self._copy_packed_weight

    def _copy_packed_weight(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
    ) -> None:
        shard_id = getattr(loaded_weight, "shard_id", None)
        if shard_id is None:
            _copy_weight(param, loaded_weight)
            return

        shard_ids = list(self._shards)
        shard_index = shard_ids.index(shard_id)
        offset = sum(self._shards[item] for item in shard_ids[:shard_index])
        size = self._shards[shard_id]
        assert loaded_weight.shape[0] == size
        param.data.narrow(0, offset, size).copy_(loaded_weight)


class _MergedColumnParallelLinear(_PackedLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        bias: bool,
        **_kwargs,
    ) -> None:
        super().__init__(
            input_size,
            output_sizes,
            shard_ids=list(range(len(output_sizes))),
            bias=bias,
        )


class _QKVParallelLinear(_PackedLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        *,
        bias: bool,
        **_kwargs,
    ) -> None:
        q_size = total_num_heads * head_size
        kv_size = total_num_kv_heads * head_size
        super().__init__(
            hidden_size,
            [q_size, kv_size, kv_size],
            shard_ids=["q", "k", "v"],
            bias=bias,
        )


class _RowParallelLinear(_ColumnParallelLinear):
    pass


class _Embedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, **_kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(vocab_size, hidden_size))
        self.weight.weight_loader = _copy_weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight)


class _LMHead(_Embedding):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, self.weight)

    def tie_weights(self, embedding: _Embedding):
        self.weight = embedding.weight
        return self


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.weight.weight_loader = _copy_weight
        self.eps = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ):
        if residual is None:
            return F.rms_norm(
                hidden_states,
                (hidden_states.shape[-1],),
                self.weight,
                self.eps,
            )
        residual = hidden_states + residual
        normalized = F.rms_norm(
            residual,
            (residual.shape[-1],),
            self.weight,
            self.eps,
        )
        return normalized, residual


class _GeluAndMul(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = hidden_states.chunk(2, dim=-1)
        return F.gelu(gate, approximate="none") * up


class _IdentityRope(nn.Module):
    def forward(self, _positions, query, key):
        return query, key


class _FixedProjection(nn.Module):
    def __init__(self, output: torch.Tensor) -> None:
        super().__init__()
        self.output = output

    def forward(self, _hidden_states: torch.Tensor):
        return self.output, None


class _FixedAttention(nn.Module):
    def __init__(self, output: torch.Tensor) -> None:
        super().__init__()
        self.output = output

    def forward(self, _query, _key, _value):
        return self.output


class _CaptureProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor):
        self.input = hidden_states
        return hidden_states, None


class _AttentionLeaf(nn.Module):
    windows: dict[str, int | None] = {}

    def __init__(self, *_args, **kwargs) -> None:
        super().__init__()
        self.windows[kwargs["prefix"]] = kwargs["per_layer_sliding_window"]

    def forward(self, query, _key, _value):
        return query


class _LogitsProcessor(nn.Module):
    def __init__(self, _vocab_size: int) -> None:
        super().__init__()

    def forward(self, lm_head: _LMHead, hidden_states: torch.Tensor):
        return lm_head(hidden_states)


def _make_all_layers(num_layers: int, layer_fn, prefix: str):
    layers = nn.ModuleList(
        layer_fn(prefix=f"{prefix}.{index}") for index in range(num_layers)
    )
    return 0, num_layers, layers


def _patch_execution_leaves(monkeypatch, pipeline=None, tp_size=1) -> None:
    pipeline = pipeline or _Pipeline(first=True, last=True)
    _AttentionLeaf.windows = {}
    monkeypatch.setattr(model_module, "get_pp_group", lambda: pipeline)
    monkeypatch.setattr(
        model_module,
        "get_tensor_model_parallel_world_size",
        lambda: tp_size,
    )
    monkeypatch.setattr(model_module, "make_layers", _make_all_layers)
    monkeypatch.setattr(model_module, "ColumnParallelLinear", _ColumnParallelLinear)
    monkeypatch.setattr(
        model_module,
        "MergedColumnParallelLinear",
        _MergedColumnParallelLinear,
    )
    monkeypatch.setattr(model_module, "QKVParallelLinear", _QKVParallelLinear)
    monkeypatch.setattr(model_module, "RowParallelLinear", _RowParallelLinear)
    monkeypatch.setattr(model_module, "VocabParallelEmbedding", _Embedding)
    monkeypatch.setattr(model_module, "ParallelLMHead", _LMHead)
    monkeypatch.setattr(model_module, "RMSNorm", _RMSNorm)
    monkeypatch.setattr(model_module, "GeluAndMul", _GeluAndMul)
    monkeypatch.setattr(model_module, "Attention", _AttentionLeaf)
    monkeypatch.setattr(model_module, "LogitsProcessor", _LogitsProcessor)
    rope_parameters: list[dict] = []

    def make_rope(**kwargs):
        rope_parameters.append(kwargs)
        return _IdentityRope()

    monkeypatch.setattr(model_module, "get_rope", make_rope)
    monkeypatch.setattr(
        model_module, "_test_rope_parameters", rope_parameters, raising=False
    )


def _spark3_test_config(*, tie_word_embeddings=False, gate=True) -> Spark3Config:
    return Spark3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        headwise_attn_output_gate=gate,
        sliding_window=8,
        max_position_embeddings=32,
        tie_word_embeddings=tie_word_embeddings,
    )


def _vllm_config(config: Spark3Config) -> VllmConfig:
    vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(hf_text_config=config)
    vllm_config.compilation_config.mode = CompilationMode.NONE
    return vllm_config


@pytest.fixture
def constructed_model(monkeypatch) -> Spark3ForCausalLM:
    _patch_execution_leaves(monkeypatch)
    return Spark3ForCausalLM(vllm_config=_vllm_config(_spark3_test_config()))


def test_model_declares_the_native_interfaces() -> None:
    assert SupportsPP in Spark3ForCausalLM.__mro__
    assert issubclass(Spark3ForCausalLM, SupportsQuant)
    assert Spark3ForCausalLM.packed_modules_mapping == {
        "q_k_v_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }


def test_full_model_constructs_and_runs_all_four_attention_types(
    constructed_model,
) -> None:
    model = constructed_model

    hidden_states = model(
        input_ids=None,
        positions=torch.arange(3),
        inputs_embeds=torch.randn(3, 16),
    )
    logits = model.compute_logits(hidden_states)

    assert all(isinstance(layer, Spark3DecoderLayer) for layer in model.model.layers)
    assert hidden_states.shape == (3, 16)
    assert logits.shape == (3, 16)
    assert list(_AttentionLeaf.windows.values()) == [8, 8, 8, None]
    assert [item["rope_parameters"] for item in model_module._test_rope_parameters] == [
        {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 1.0,
        },
        {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 1.0,
        },
        {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 1.0,
        },
        {
            "rope_theta": 5_000_000.0,
            "partial_rotary_factor": 0.25,
        },
    ]
    assert model.embed_input_ids(torch.tensor([1, 2])).shape == (2, 16)


def test_headwise_gate_can_be_disabled(monkeypatch) -> None:
    _patch_execution_leaves(monkeypatch)
    model = Spark3ForCausalLM(vllm_config=_vllm_config(_spark3_test_config(gate=False)))

    assert all(not hasattr(layer.self_attn, "g_proj") for layer in model.model.layers)


def test_attention_gate_is_applied_headwise_after_attention() -> None:
    attention = Spark3Attention.__new__(Spark3Attention)
    nn.Module.__init__(attention)
    attention.q_size = 4
    attention.kv_size = 2
    attention.num_heads = 2
    attention.head_dim = 2
    attention.headwise_attn_output_gate = True
    attention.q_k_v_proj = _FixedProjection(torch.zeros(1, 8))
    attention.rotary_emb = _IdentityRope()
    attention.core_attention = _FixedAttention(
        torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float16)
    )
    attention.g_proj = _FixedProjection(
        torch.tensor([[0.0, torch.log(torch.tensor(3.0)).item()]])
    )
    attention.out_proj = _CaptureProjection()

    output = attention(torch.tensor([0]), torch.zeros(1, 4))
    expected = torch.tensor([[0.5, 1.0, 2.25, 3.0]], dtype=torch.float16)

    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(attention.out_proj.input, expected)


@pytest.mark.parametrize(
    ("source", "target", "shard_id"),
    [
        (
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_k_v_proj.weight",
            "q",
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.q_k_v_proj.weight",
            "k",
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.q_k_v_proj.weight",
            "v",
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            0,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            1,
        ),
        (
            "model.layers.0.self_attn.q_k_v_proj.weight",
            "model.layers.0.self_attn.q_k_v_proj.weight",
            None,
        ),
    ],
)
def test_checkpoint_name_mapping(source, target, shard_id) -> None:
    tensor = torch.empty(0)
    [(mapped_name, mapped_tensor)] = list(
        Spark3ForCausalLM.hf_to_vllm_mapper.apply([(source, tensor)])
    )

    assert mapped_name == target
    assert getattr(mapped_tensor, "shard_id", None) == shard_id


def test_actual_loader_packs_split_qkv_and_geglu_weights(constructed_model) -> None:
    model = constructed_model
    logical_weights = [
        ("model.layers.0.self_attn.q_proj.weight", torch.full((16, 16), 1.0)),
        ("model.layers.0.self_attn.k_proj.weight", torch.full((8, 16), 2.0)),
        ("model.layers.0.self_attn.v_proj.weight", torch.full((8, 16), 3.0)),
        ("model.layers.0.mlp.gate_proj.weight", torch.full((24, 16), 4.0)),
        ("model.layers.0.mlp.up_proj.weight", torch.full((24, 16), 5.0)),
    ]

    loaded = model.load_weights(logical_weights)

    qkv = model.model.layers[0].self_attn.q_k_v_proj.weight
    gate_up = model.model.layers[0].mlp.gate_up_proj.weight
    torch.testing.assert_close(qkv[:16], torch.full((16, 16), 1.0))
    torch.testing.assert_close(qkv[16:24], torch.full((8, 16), 2.0))
    torch.testing.assert_close(qkv[24:], torch.full((8, 16), 3.0))
    torch.testing.assert_close(gate_up[:24], torch.full((24, 16), 4.0))
    torch.testing.assert_close(gate_up[24:], torch.full((24, 16), 5.0))
    assert "model.layers.0.self_attn.q_k_v_proj.weight" in loaded
    assert "model.layers.0.mlp.gate_up_proj.weight" in loaded


def test_actual_loader_accepts_the_reference_fused_qkv_name(constructed_model) -> None:
    model = constructed_model
    fused = torch.arange(32 * 16, dtype=torch.float32).view(32, 16)

    loaded = model.load_weights([("model.layers.0.self_attn.q_k_v_proj.weight", fused)])

    torch.testing.assert_close(
        model.model.layers[0].self_attn.q_k_v_proj.weight,
        fused,
    )
    assert loaded == {"model.layers.0.self_attn.q_k_v_proj.weight"}


@pytest.mark.parametrize(
    ("first", "last", "tied", "has_embedding", "has_head"),
    [
        (True, False, False, True, False),
        (False, False, False, False, False),
        (False, True, False, False, True),
        (False, True, True, True, True),
        (True, True, True, True, True),
    ],
)
def test_pipeline_endpoints_allocate_tied_embeddings_correctly(
    monkeypatch,
    first,
    last,
    tied,
    has_embedding,
    has_head,
) -> None:
    _patch_execution_leaves(
        monkeypatch,
        pipeline=_Pipeline(first=first, last=last),
    )
    model = Spark3ForCausalLM(
        vllm_config=_vllm_config(_spark3_test_config(tie_word_embeddings=tied))
    )

    assert isinstance(model.model.embedding, _Embedding) is has_embedding
    assert isinstance(model.lm_head, _LMHead) is has_head
    if not has_embedding:
        assert isinstance(model.model.embedding, PPMissingLayer)
    if not has_head:
        assert isinstance(model.lm_head, PPMissingLayer)
    if last and tied:
        assert model.lm_head.weight is model.model.embedding.weight


@pytest.mark.parametrize(
    ("tp_size", "heads", "kv_heads", "message"),
    [
        (3, 8, 2, "num_attention_heads"),
        (3, 12, 4, "num_key_value_heads"),
        (6, 12, 4, "TP size"),
    ],
)
def test_attention_rejects_invalid_tensor_parallel_head_layouts(
    monkeypatch,
    tp_size,
    heads,
    kv_heads,
    message,
) -> None:
    _patch_execution_leaves(monkeypatch, tp_size=tp_size)
    config = Spark3Config(
        hidden_size=96,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=8,
    )

    with pytest.raises(ValueError, match=message):
        Spark3Attention(
            config=config,
            cache_config=None,
            quant_config=None,
            prefix="model.layers.0.self_attn",
        )
