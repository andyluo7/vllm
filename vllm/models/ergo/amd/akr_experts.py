# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routes `relu2_norm_experts` and `fused_ep`: Ergo's routed experts on
amd_kernels.

`relu2_norm_experts` runs one rank's routes and the per-expert-norm finalize
(`ErgoMoE._finalize_routes`) in one call, behind the AITER MXFP4 experts
(`post_gemm2_fused`). `fused_ep` replaces the experts and the DP all-gather /
reduce-scatter around them under DP = EP. Its dispatch and combine are
collective: the branch is decided on the DP group's largest step, so every EP
rank takes the same one; building its context and the warm-up are collectives
too, run at load on every rank in the same order, before graph capture.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.amd_kernels_routes import covered
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .akr_routes import MAX_ROWS, ROUTES

if TYPE_CHECKING:
    from ..configs import ErgoConfig
    from ..nvidia.moe import ErgoMoE


def _aiter_mxfp4(experts) -> bool:
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
    )

    return isinstance(experts, AiterMxfp4Experts)


def _weights(moe: "ErgoMoE", experts, prepare: bool) -> Any:
    from amd_kernels.moe import (
        prepare_relu2_norm_expert_weights,
        relu2_norm_expert_weights,
    )

    routed = moe.experts.routed_experts
    qc = experts.quant_config
    make = prepare_relu2_norm_expert_weights if prepare else relu2_norm_expert_weights
    return make(
        routed.w13_weight,
        qc.w1_scale,
        routed.w2_weight,
        qc.w2_scale,
        moe.top_k,
        shuffled=True,
    )


def contiguous_expert_offset(moe: "ErgoMoE") -> int | None:
    """The first global id of this rank's experts when they are one contiguous
    block in slot order (the kernel then takes the router's global ids)."""
    routed = moe.experts.routed_experts
    expert_map = routed._expert_map
    if routed.moe_config.moe_parallel_config.enable_eplb:
        return None
    if expert_map is None:
        return 0
    slots = expert_map.tolist()
    n = moe.n_local_physical_experts
    if 0 not in slots:
        return None
    first = slots.index(0)
    local = [s for s in slots if s >= 0]
    if slots[first : first + n] != list(range(n)) or len(local) != n:
        return None
    return first


@triton.jit(do_not_specialize=["num_routes"])
def _local_expert_ids_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    num_routes,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < num_routes
    ids = tl.load(topk_ids_ptr + offs, mask=in_range, other=-1)
    if HAS_EXPERT_MAP:
        local = tl.load(expert_map_ptr + tl.where(ids >= 0, ids, 0), mask=in_range)
        ids = tl.where(ids >= 0, local, -1)
    tl.store(out_ptr + offs, ids.to(tl.int32), mask=in_range)


def local_expert_ids(
    topk_ids: torch.Tensor, expert_map: torch.Tensor | None
) -> torch.Tensor:
    """Global expert ids -> this rank's local slots through the -1/local-slot
    `expert_map`, -1 for padding and remote routes, in one launch."""
    topk_ids = topk_ids.contiguous()
    out = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
    num_routes = topk_ids.numel()
    block = 1024
    _local_expert_ids_kernel[(triton.cdiv(num_routes, block),)](
        topk_ids,
        topk_ids if expert_map is None else expert_map,
        out,
        num_routes,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK=block,
    )
    return out


class Relu2NormExperts:
    """`post_gemm2_fused` of one layer's AITER MXFP4 experts."""

    def __init__(self, moe: "ErgoMoE", weights) -> None:
        self.routed = moe.experts.routed_experts
        self.weights = weights
        self.eps = moe.eps
        self.expert_offset = contiguous_expert_offset(moe)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor,
    ) -> bool:
        from amd_kernels.moe import relu2_norm_experts, relu2_norm_experts_blocker

        norm_scale = self.routed.expert_output_norm_scale
        args = (hidden_states, None, self.weights, topk_weights)
        reason = relu2_norm_experts_blocker(
            *args, topk_ids, norm_scale, self.eps, out=output
        )
        if not covered("relu2_norm_experts", reason):
            return False
        if self.expert_offset is None:
            topk_ids = local_expert_ids(topk_ids, self.routed._expert_map)
        relu2_norm_experts(
            *args,
            topk_ids,
            norm_scale,
            self.eps,
            out=output,
            expert_offset=self.expert_offset or 0,
        )
        return True


def prepare_experts(moe: "ErgoMoE", experts) -> None:
    """Route `relu2_norm_experts` on one layer with whole expert rows."""
    reason = None
    if not _aiter_mxfp4(experts):
        reason = f"{type(experts).__name__} experts, not AITER MXFP4"
    elif moe.experts.routed_experts.moe_config.qat_activation_key != kMxfp8Dynamic:
        reason = "the experts were not trained on MXFP8 activations"
    else:
        weights = _weights(moe, experts, prepare=True)
        if not isinstance(weights, str):
            experts.post_gemm2_fused = Relu2NormExperts(moe, weights)
            return
        reason = weights
    covered("relu2_norm_experts", reason)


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


# expert-parallel contexts of this process, by layer geometry
_contexts: dict[tuple, Any] = {}


class FusedEp:
    """Route `fused_ep` of one layer."""

    def __init__(self, args: dict[str, int]) -> None:
        self.args = args
        self.ep: Any = None
        self.weights: Any = None
        self.norm_scale: torch.Tensor | None = None

    @classmethod
    def from_layer(cls, moe: "ErgoMoE", config: "ErgoConfig") -> "FusedEp | None":
        """The route when it serves the layer (decided at construction, the
        same on every rank)."""
        if not ROUTES.on("fused_ep"):
            return None
        args = dict(
            hidden=config.hidden_size,
            inter=config.moe_intermediate_size,
            top_k=moe.top_k,
            experts_per_rank=moe.n_local_physical_experts,
            max_tokens=MAX_ROWS,
        )
        moe_parallel = moe.experts.routed_experts.moe_config.moe_parallel_config
        if not moe_parallel.use_ep or moe_parallel.dp_size != moe_parallel.ep_size:
            reason = "it needs DP = EP (TP 1)"
        elif moe.is_sequence_parallel or moe.n_redundant_experts:
            reason = "sequence-parallel MoE and EPLB are not supported"
        else:
            from amd_kernels.moe import relu2_norm_expert_parallel_blocker

            ep = get_ep_group()
            reason = relu2_norm_expert_parallel_blocker(
                ep.rank_in_group, ep.world_size, ep.cpu_group, None, **args
            )
        return cls(args) if covered("relu2_norm_expert_parallel", reason) else None

    def prepare(self, moe: "ErgoMoE", experts) -> bool:
        """Bind the layer's weights and every EP rank's expert norm scales (the
        combine runs on the source rank); False when the route cannot serve."""
        if not _aiter_mxfp4(experts):
            ROUTES.fail("fused_ep", f"{type(experts).__name__} experts")
            return False
        from amd_kernels.moe import relu2_norm_expert_parallel

        ep = get_ep_group()
        routed = moe.experts.routed_experts
        self.weights = _weights(moe, experts, prepare=False)
        self.norm_scale = ep.all_gather(
            routed.expert_output_norm_scale.data.contiguous(), dim=0
        )
        key = tuple(self.args.values())
        if key not in _contexts:
            device = torch.device("cuda", torch.accelerator.current_device_index())
            ctx = relu2_norm_expert_parallel(
                ep.rank_in_group, ep.world_size, ep.cpu_group, device, **self.args
            )
            ctx.warm_up(self.weights)
            _contexts[key] = ctx
        self.ep = _contexts[key]
        return True

    def forward(
        self, moe: "ErgoMoE", hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        """The routed output of this DP rank's tokens: the fused kernel when
        every DP rank has at most `MAX_ROWS` tokens, else the stock path."""
        max_tokens, mean_tokens = tokens_across_dp(hidden_states.shape[0])
        if max_tokens > MAX_ROWS:
            return moe.experts(hidden_states=hidden_states, router_logits=router_logits)
        router = moe.experts.router
        topk_weights, topk_ids = router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        is_padding = get_moe_padding_mask(hidden_states.shape[0])
        if is_padding is not None and not router.masks_padding:
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        # Tiles sized for the mean load: a rank idle in this step still
        # receives its share of the busy ranks' routes.
        return self.ep(
            hidden_states,
            None,
            self.weights,
            topk_weights,
            topk_ids,
            self.norm_scale,
            moe.eps,
            out=torch.empty_like(hidden_states),
            rows_hint=mean_tokens,
        )


def _ergo_fused_ep_moe(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer: ErgoMoE = get_forward_context().no_compile_layers[layer_name]
    assert layer.fused_ep is not None
    return layer.fused_ep.forward(layer, hidden_states, router_logits)


def _ergo_fused_ep_moe_fake(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="ergo_fused_ep_moe",
    op_func=_ergo_fused_ep_moe,
    fake_impl=_ergo_fused_ep_moe_fake,
)
