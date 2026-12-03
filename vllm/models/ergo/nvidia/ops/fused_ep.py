# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Comm-fused expert-parallel Ergo MoE on ROCm (amd-kernels, FlyDSL): the
dispatch, the ReLU² MXFP4 experts, the per-expert output RMSNorm and the
weighted combine of every EP rank's tokens in one launch, in place of the
all-gather / reduce-scatter of DP + EP."""

import functools
from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from ..moe import ErgoMoE


@functools.cache
def amd_kernels_fused_ep():
    """The amd-kernels package, None when it is not installed."""
    try:
        import amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 as pkg  # noqa: E501
    except ImportError:
        return None
    return pkg


_EXPERT_PARALLEL: dict[int, object] = {}


def expert_parallel(
    world: int, epr: int, warm_up_weights, fp8_return: bool = False
) -> object:
    """The process' `ExpertParallel`, shared by every layer (calls run one at a
    time). A collective on first use: every EP rank creates it and runs every
    kernel variant once, before graph capture."""
    device_index = torch.accelerator.current_device_index()
    ep = _EXPERT_PARALLEL.get(device_index)
    if ep is None:
        ep_group = get_ep_group()
        ep = amd_kernels_fused_ep().ExpertParallel(
            ep_group.rank_in_group,
            world,
            ep_group.cpu_group,
            torch.device("cuda", device_index),
            epr=epr,
        )
        ep.warm_up(warm_up_weights, fp8_return=fp8_return)
        _EXPERT_PARALLEL[device_index] = ep
    assert (ep.world, ep.epr) == (world, epr)
    return ep


def tokens_across_dp(num_tokens: int) -> tuple[int, int]:
    """The largest and the mean (rounded up) token count of this step over the
    DP ranks, the same on every rank."""
    if is_forward_context_available():
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is not None:
            counts = dp_metadata.num_tokens_across_dp_cpu
            return int(counts.max()), -(-int(counts.sum()) // counts.numel())
    # Warmup and profiling: every rank runs the same token counts.
    return num_tokens, num_tokens


def _ergo_fused_ep_moe(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer: ErgoMoE = get_forward_context().no_compile_layers[layer_name]
    return layer.fused_ep_forward(hidden_states, router_logits)


def _ergo_fused_ep_moe_fake(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="ergo_fused_ep_moe",
    op_func=_ergo_fused_ep_moe,
    fake_impl=_ergo_fused_ep_moe_fake,
)
