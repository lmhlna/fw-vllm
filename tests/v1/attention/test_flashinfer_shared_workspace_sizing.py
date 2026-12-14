# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared FlashInfer workspace sizing across heterogeneous attention groups."""

from typing import Any

import pytest
import torch

pytest.importorskip("flashinfer")

import vllm.v1.attention.backends.utils as backend_utils
from tests.v1.core.utils import full_layer, new_kv_cache_spec
from vllm import envs
from vllm.config import (
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport
from vllm.v1.attention.backends.composite import (
    MMPrefixAttentionRouting,
    create_composite_attention_backend,
)
from vllm.v1.attention.backends.flashinfer import (
    FLASHINFER_PREFILL_WORKSPACE_BYTES_PER_ELEM,
    FlashInferBackend,
    FlashInferImpl,
    FlashInferMetadataBuilder,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu import attn_utils

_BLOCK_SIZE = 16
_MAX_MODEL_LEN = 8192


def _make_vllm_config(max_num_batched_tokens: int) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(max_model_len=_MAX_MODEL_LEN),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=64,
            max_model_len=_MAX_MODEL_LEN,
            is_encoder_decoder=False,
        ),
    )


class _FakeFlashInferImpl(FlashInferImpl):
    def __init__(self, num_heads: int, head_size: int = 128) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = head_size**-0.5
        self.sliding_window = None
        self.sinks = None


class _FakeAttentionLayer:
    def __init__(self, num_heads: int, backend: Any) -> None:
        self.num_heads = num_heads
        self.impl = _FakeFlashInferImpl(num_heads)
        self.backend = backend
        self.kv_sharing_target_layer_name = None
        self.sliding_window = None
        self.mm_prefix_clamp_sliding_window = False

    def get_attn_backend(self) -> Any:
        return self.backend


def _spec(head_size: int):
    return new_kv_cache_spec(
        block_size=_BLOCK_SIZE,
        num_kv_heads=8,
        head_size=head_size,
        dtype=torch.bfloat16,
    )


def _init_attn_groups(
    monkeypatch: pytest.MonkeyPatch,
    max_num_batched_tokens: int,
    specs: dict[str, Any],
    layers: dict[str, _FakeAttentionLayer],
    device: torch.device,
):
    def lookup(_config, _layer_type, layer_names=None):
        return (
            dict(layers) if layer_names is None else {n: layers[n] for n in layer_names}
        )

    vllm_config = _make_vllm_config(max_num_batched_tokens)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lookup)
    monkeypatch.setattr(backend_utils, "get_layers_from_vllm_config", lookup)
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _cfg: {})
    monkeypatch.setattr(
        attn_utils,
        "get_kv_sharing_fast_prefill_eligible_layers",
        lambda *_args, **_kwargs: set(),
    )
    vllm_config.compilation_config.static_forward_context.update(layers)
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {name: full_layer(spec) for name, spec in specs.items()}
            )
        ],
    )
    with set_current_vllm_config(vllm_config):
        attn_groups, _, _ = attn_utils.init_attn_backend(
            kv_cache_config, vllm_config, device
        )
    return attn_groups


def _leaf_builders(attn_groups) -> list[Any]:
    leaves: list[Any] = []

    def visit(builder) -> None:
        general = getattr(builder, "general_builder", None)
        causal = getattr(builder, "causal_builder", None)
        if general is not None and causal is not None:
            visit(general)
            visit(causal)
        else:
            leaves.append(builder)

    for groups in attn_groups:
        for group in groups:
            for builder in group.metadata_builders:
                visit(builder)
    return leaves


def _expected_workspace_bytes(heads: int, head_dim: int, chunk: int) -> int:
    estimate = chunk * heads * head_dim * FLASHINFER_PREFILL_WORKSPACE_BYTES_PER_ELEM
    return max(envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE, estimate)


def _assert_single_shared_workspace(attn_groups, expected_bytes: int) -> torch.Tensor:
    leaves = _leaf_builders(attn_groups)
    allocated = {
        leaf._workspace_buffer.data_ptr(): leaf._workspace_buffer
        for leaf in leaves
        if getattr(leaf, "_workspace_buffer", None) is not None
    }
    assert len(allocated) == 1, f"expected 1 allocation, got {len(allocated)}"
    (shared,) = allocated.values()
    assert shared.nbytes == expected_bytes
    for leaf in leaves:
        workspace = leaf._get_workspace_buffer()
        assert workspace is not None
        assert workspace.data_ptr() == shared.data_ptr()
    return shared


class _CompositeGeneralBackend(FlashInferBackend):
    pass


@pytest.mark.parametrize("chunk", [4096, 8192])
def test_step3p5_shares_largest_group_workspace(
    monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    device = torch.device(
        "cuda" if chunk >= 8192 and torch.cuda.is_available() else "cpu"
    )
    for heads in ((64, 96), (96, 64)):
        specs = {f"layers.{i}": _spec(128) for i in range(2)}
        layers = {
            f"layers.{i}": _FakeAttentionLayer(heads[i], FlashInferBackend)
            for i in range(2)
        }
        attn_groups = _init_attn_groups(monkeypatch, chunk, specs, layers, device)
        assert len(attn_groups[0]) == 2
        _assert_single_shared_workspace(
            attn_groups, _expected_workspace_bytes(96, 128, chunk)
        )


def test_gemma4_composite_group_adopts_largest_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composite_backend = create_composite_attention_backend(
        _CompositeGeneralBackend,
        FlashInferBackend,
        name="CompositeFlashInferTest",
        backend_name="CompositeFlashInferTest",
        module=__name__,
        routing_policy=MMPrefixAttentionRouting,
    )
    specs = {"gemma4.0": _spec(256), "gemma4.1": _spec(512)}
    layers = {
        "gemma4.0": _FakeAttentionLayer(16, composite_backend),
        "gemma4.1": _FakeAttentionLayer(16, FlashInferBackend),
    }
    attn_groups = _init_attn_groups(
        monkeypatch, 4096, specs, layers, torch.device("cpu")
    )
    assert attn_groups[0][0].backend is composite_backend
    shared = _assert_single_shared_workspace(
        attn_groups, _expected_workspace_bytes(16, 512, 4096)
    )
    composite_builder = attn_groups[0][0].metadata_builders[0]
    for builder in (
        composite_builder.general_builder,
        composite_builder.causal_builder,
    ):
        workspace = builder._get_workspace_buffer()
        assert workspace is not None
        assert workspace.data_ptr() == shared.data_ptr()


class _StubRouting:
    capture_variant = 0

    def __init__(self, layer_names: list[str], vllm_config: VllmConfig) -> None:
        pass

    def select(self, metadata) -> int:
        return 0

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        return AttentionCGSupport.ALWAYS

    @staticmethod
    def variant_uses_mm_prefix(variant: int) -> bool:
        return False


class _StubBuilder:
    requires_block_table_width = False
    reorder_batch_threshold = None
    size = 0
    provide = True

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        self._workspace_buffer = None

    def _get_workspace_buffer_size(self) -> int:
        return self.size

    def _get_workspace_buffer(self):
        if not self.provide:
            return None
        if self._workspace_buffer is None:
            self._workspace_buffer = torch.zeros(self.size, dtype=torch.uint8)
        return self._workspace_buffer

    def set_workspace_buffer(self, workspace_buffer) -> None:
        self._workspace_buffer = workspace_buffer

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        return AttentionCGSupport.ALWAYS


def _stub_backend(size: int, provide: bool, name: str) -> type[AttentionBackend]:
    builder_cls = type(
        f"StubBuilder{size}{provide}",
        (_StubBuilder,),
        {"size": size, "provide": provide},
    )
    return type(
        name,
        (FlashInferBackend,),
        {
            "get_builder_cls": staticmethod(lambda: builder_cls),
            "get_name": staticmethod(lambda: name),
        },
    )


@pytest.mark.parametrize(
    ("general_size", "general_provide", "causal_size", "expected"),
    [
        (800, True, 400, 800),
        (400, True, 800, 800),
        (800, False, 400, 400),
        (400, False, 800, 800),
    ],
)
def test_composite_picks_largest_available_workspace(
    general_size: int,
    general_provide: bool,
    causal_size: int,
    expected: int,
) -> None:
    composite_backend = create_composite_attention_backend(
        _stub_backend(general_size, general_provide, "StubGeneralBackend"),
        _stub_backend(causal_size, True, "StubCausalBackend"),
        name="StubCompositeBackend",
        backend_name="StubCompositeBackend",
        module=__name__,
        routing_policy=_StubRouting,
    )
    builder = composite_backend.get_builder_cls()(
        _spec(128), ["stub"], _make_vllm_config(4096), torch.device("cpu")
    )
    workspace = builder._get_workspace_buffer()
    assert workspace is not None
    assert workspace.nbytes == expected
    assert builder._get_workspace_buffer_size() == max(general_size, causal_size)
    assert builder.general_builder._workspace_buffer is not None
    assert builder.causal_builder._workspace_buffer is not None
    assert builder.general_builder._workspace_buffer.data_ptr() == workspace.data_ptr()
    assert builder.causal_builder._workspace_buffer.data_ptr() == workspace.data_ptr()


def test_set_workspace_buffer_rejects_undersized_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_config = _make_vllm_config(4096)
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda *_args, **_kwargs: {
            "layers.0": _FakeAttentionLayer(96, FlashInferBackend)
        },
    )
    with set_current_vllm_config(vllm_config):
        builder = FlashInferMetadataBuilder(
            _spec(128), ["layers.0"], vllm_config, torch.device("cpu")
        )
    required = builder._get_workspace_buffer_size()
    assert required == _expected_workspace_bytes(96, 128, 4096)
    with pytest.raises(ValueError, match="too small"):
        builder.set_workspace_buffer(torch.zeros(required - 1, dtype=torch.uint8))
