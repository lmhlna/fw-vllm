# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill (the mixer's `gdp_prefill`) and FlashInfer's decode/verify
kernel in the mixer's argument layout, against the recurrence: per token the
state decays once, takes `num_householder` beta-gated delta steps, and is read
out with the query."""

import pytest
import torch
import torch.nn.functional as F

from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_prefill,
    gdp_state_dtype,
    missing_gdp_kernels,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .utils import build, make_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's GDP kernels on SM90 or SM10x",
)
KEY, VALUE = 128, 64  # the head widths the decode kernel serves


@pytest.fixture(autouse=True)
def _forward_context(dist_init, workspace_init):
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _mixer(heads: int, steps: int = 2) -> NemotronShortcutGDPMixer:
    config = make_config(
        gdp_num_heads=heads,
        gdp_num_groups=heads,
        gdp_head_dim=VALUE,
        gdp_key_head_dim=KEY,
        gdp_num_householder=steps,
    )
    return build(lambda: NemotronShortcutGDPMixer(config, prefix="gdp"))


def _normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _step(mixer, state, q, k, v, a, b, l2norm: bool = True):
    """One token of the recurrence over `state` [rows, heads, VALUE, KEY]."""
    norm = _normalize if l2norm else torch.Tensor.float
    decay = (-mixer.A_log.exp() * F.softplus(a.float() + mixer.dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(mixer.num_householder):
        key = norm(k[:, j])
        residual = v[:, j].float() - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].float().sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * norm(q)[:, :, None]).sum(-1) / KEY**0.5


@pytest.mark.parametrize("heads", [4, 10, 24])
@pytest.mark.parametrize("width", [1, 4, 8, 16])
@pytest.mark.parametrize("batch", [1, 8])
def test_decode_kernel_matches_recurrence_and_scatter(width, batch, heads):
    """Decode and verify keep every accepted token's state snapshot, skip
    unallocated (-1) slots and leave the other slots alone, also in a graph."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    mixer = _mixer(heads)
    device = mixer.A_log.device
    torch.manual_seed(123)
    heads, n = mixer.num_heads, mixer.num_householder
    q = torch.randn(batch, width, heads, KEY, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, width, n, heads, KEY, device=device, dtype=q.dtype)
    v = torch.randn(batch, width, n, heads, VALUE, device=device, dtype=q.dtype)
    a = torch.randn(batch, width, heads, device=device, dtype=q.dtype)
    b = torch.randn(batch, width, n, heads, device=device, dtype=q.dtype)
    pool = torch.randn(batch * (width + 1) + 1, heads, VALUE, KEY, device=device)
    original = pool.clone()
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    slots = torch.arange(
        batch + 1, batch * (width + 1) + 1, device=device, dtype=torch.int32
    ).reshape(batch, width)
    slots[-1, -1] = -1  # an unallocated snapshot, as in a ragged window
    state = original[read.long()].clone()
    expected_pool = original.clone()
    expected = torch.empty_like(v[:, :, 0], dtype=torch.float32)
    for t in range(width):
        expected[:, t] = _step(
            mixer, state, q[:, t], k[:, t], v[:, t], a[:, t], b[:, t]
        )
        valid = slots[:, t] >= 0
        expected_pool[slots[valid, t].long()] = state[valid]

    def run(out):
        return cake_gated_delta_product_mtp(
            q,
            k,
            v,
            pool,
            read,
            mixer.A_log.float(),
            a,
            mixer.dt_bias.float(),
            b,
            output=out,
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
        )

    out = torch.full_like(v[:, :, 0], float("nan"))
    actual, returned_pool = run(out)
    assert actual.data_ptr() == out.data_ptr()
    assert returned_pool.data_ptr() == pool.data_ptr()
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool, expected_pool, atol=2e-4, rtol=2e-3)
    torch.testing.assert_close(pool[0], original[0], atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    pool.copy_(original)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool, expected_pool, atol=2e-4, rtol=2e-3)


@pytest.mark.parametrize("drafts", [(3, 1, 0, 3), (0, 0)])
def test_ragged_verify_runs_without_sync_and_in_a_graph(drafts):
    """Rows with fewer drafts than the MTP width (budget-trimmed, or none at all)
    verify without a GPU-to-CPU sync and under graph capture; the replay
    matches the eager result."""
    mixer = _mixer(4).to(torch.bfloat16)
    device = mixer.A_log.device
    torch.manual_seed(5)
    width, batch = 4, len(drafts)
    lens = [d + 1 for d in drafts]
    tokens, slots = sum(lens), batch * width + 1
    conv_len = mixer.conv_kernel_size - 1 + width - 1
    conv = torch.randn(slots, conv_len, mixer.conv_dim, device=device).bfloat16()
    conv = conv.transpose(-1, -2).contiguous() if is_conv_state_dim_first() else conv
    conv_view = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
    ssm = torch.randn(slots, mixer.num_heads, VALUE, KEY, device=device) * 0.1
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=batch,
        num_spec_decode_tokens=tokens,
        num_actual_tokens=tokens,
        spec_query_start_loc=torch.tensor([0, *lens], device=device)
        .cumsum(0)
        .to(torch.int32),
        spec_state_indices_tensor=torch.arange(
            1, slots, device=device, dtype=torch.int32
        ).view(batch, width),
        num_accepted_tokens=torch.ones(batch, device=device, dtype=torch.int32),
    )
    vkq = torch.randn(tokens, mixer.conv_dim, device=device).bfloat16()
    b = torch.randn(tokens, mixer.num_householder * mixer.num_heads, device=device)
    a = torch.randn(tokens, mixer.num_heads, device=device).bfloat16()
    weights = mixer.conv1d.weight.view(mixer.conv1d.weight.size(0), -1)
    # The branch updates both states, and the conv writes its output over vkq.
    original = [t.clone() for t in (conv, ssm, vkq)]

    def run():
        return mixer._spec_branch(
            metadata, vkq, b.bfloat16(), a, weights, conv_view, ssm
        )

    torch.cuda.set_sync_debug_mode("error")
    try:
        eager = run().clone()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    eager_states = conv.clone(), ssm.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for t, saved in zip((conv, ssm, vkq), original):
        t.copy_(saved)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(captured, eager, atol=0, rtol=0)
    torch.testing.assert_close(conv, eager_states[0], atol=0, rtol=0)
    torch.testing.assert_close(ssm, eager_states[1], atol=0, rtol=0)


@pytest.mark.parametrize("heads", [4, 24])
@pytest.mark.parametrize(
    "lengths,fp16",
    [((1,), False), ((7, 130), False), ((64, 1, 200), False), ((1, 7, 0), True)],
)
def test_prefill_kernel_matches_recurrence(lengths, heads, fp16):
    """Prefill over packed sequences of different lengths, from initial
    states, with each token's Householder steps on dim 1."""
    mixer = _mixer(heads, steps=3 if fp16 else 2)
    device = mixer.A_log.device
    torch.manual_seed(7)
    heads, n, tokens = mixer.num_heads, mixer.num_householder, sum(lengths)
    q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
    k = _normalize(torch.randn(tokens, n, heads, KEY, device=device)).bfloat16()
    v = torch.randn(tokens, n, heads, VALUE, device=device, dtype=torch.bfloat16)
    a = torch.randn(tokens, heads, device=device, dtype=torch.bfloat16)
    b = torch.randn(tokens, n, heads, device=device, dtype=torch.bfloat16)
    starts_cpu = torch.tensor([0, *lengths], device="cpu").cumsum(0, dtype=torch.int32)
    starts = starts_cpu.to(device)
    decay = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    inputs = q, k, v, decay, b.float().sigmoid()
    if fp16:
        # A cached row, a new row with dirty storage, and padding.
        conv, dtype = gdp_state_dtype(q.dtype, "bfloat16", "float16")
        assert conv == q.dtype and dtype == torch.float16
        read = torch.tensor([3, -1, -1], device=device, dtype=torch.int32)
        write = torch.tensor([3, 1, -1], device=device, dtype=torch.int32)
        backing = torch.randn(5, heads + 1, VALUE, KEY, device=device, dtype=dtype)
        backing.mul_(0.1)
        pool = backing[:, :heads]
        original = backing.clone()
        initial = pool[write[:2]].float()
        initial[1].zero_()

        def run():
            return gdp_prefill(
                *inputs, pool, starts, starts_cpu, slots=(read, write), philox_rounds=7
            )

        _, returned = run()
        assert returned.data_ptr() == pool.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, _ = run()
        backing.copy_(original)
        graph.replay()
        first = pool.clone()
        backing.copy_(original)
        graph.replay()
        for slot in (1, 3):
            assert not torch.equal(first[slot], pool[slot])
        assert torch.equal(backing[::2], original[::2])
        assert torch.equal(backing[:, heads], original[:, heads])
        last = pool[write[:2]].float()
    else:
        initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device) * 0.1
        out, last = gdp_prefill(*inputs, initial.clone(), starts, starts_cpu)
    expected = torch.empty(tokens, heads, VALUE, device=device)
    for request, (start, stop) in enumerate(zip(starts_cpu[:-1], starts_cpu[1:])):
        if start == stop:
            continue
        state = initial[request : request + 1].clone()
        for t in range(int(start), int(stop)):
            row = slice(t, t + 1)
            expected[row] = _step(
                mixer, state, q[row], k[row], v[row], a[row], b[row], l2norm=False
            )
        # The kernel sums in chunks, the reference token by token: over 200
        # tokens a few state entries drift by ~2.5e-3.
        torch.testing.assert_close(last[request], state[0], atol=5e-3, rtol=2e-2)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
