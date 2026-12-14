# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModularBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream, direct_register_custom_op

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import pack_routes

if TYPE_CHECKING:
    from ..amd.akr_experts import FusedEp


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return output


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        """`reduce_results` False: the routed and shared outputs are this TP
        rank's partials (the sublayer boundary all-reduces them)."""
        super().__init__()
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            reduce_results=reduce_results,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        # Without EP the experts are TP-sharded and their rows partial: the
        # hook all-reduces them with the shared expert's before the norm.
        self.tp_experts = moe_parallel.tp_size > 1
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence "
                    "parallelism; enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = routed_experts.expert_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            # Remote experts (-1) sort first, then local slots in order.
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        expert_output_norm_scale = nn.Parameter(
            torch.empty(
                self.n_local_physical_experts, hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {
                "weight_loader": lambda param, weight: default_weight_loader(
                    param, weight[local_logical]
                )
            },
        )
        routed_experts.register_parameter(
            "expert_output_norm_scale", expert_output_norm_scale
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows, together with the routes' when the experts are too.
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results and not self.tp_experts,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

        self.prefix = prefix
        self.fused_ep: FusedEp | None = None
        if current_platform.is_rocm():
            from ..amd import akr_experts

            self.fused_ep = akr_experts.FusedEp.from_layer(self, config)
        if self.fused_ep is not None:
            vllm_config.compilation_config.static_forward_context[prefix] = self
        # The shared expert on a second stream: only without collectives in it
        # (the boundary reduces), so two streams never issue communication.
        self.use_shared_stream = (
            current_platform.is_rocm()
            and not reduce_results
            and not self.tp_experts
            and self.fused_ep is None
            and not self.is_sequence_parallel
        )
        if self.use_shared_stream:
            vllm_config.compilation_config.static_forward_context[prefix] = self
            self._shared_events = (torch.cuda.Event(), torch.cuda.Event())

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales.
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def process_weights_after_loading(self) -> None:
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        hookable: tuple[type, ...] = (
            DeepGemmExperts,
            MarlinExperts,
            TritonExperts,
            TrtLlmMxfp4ExpertsModularBase,
        )
        if current_platform.is_rocm():
            from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
                AiterMxfp4Experts,
            )

            hookable += (AiterMxfp4Experts,)
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, Marlin, Triton, TRTLLM-Gen MXFP4 or AITER MXFP4 "
                "experts; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        experts.post_gemm2_hook = self._finalize_routes
        if current_platform.is_rocm() and not self.tp_experts:
            from ..amd.akr_experts import prepare_experts
            from ..amd.akr_routes import ROUTES

            self._warm_up_finalize()
            # Whole expert rows: the amd_kernels experts fuse the finalize.
            if ROUTES.on("relu2_norm_experts"):
                prepare_experts(self, experts)
        if self.fused_ep is not None and not self.fused_ep.prepare(self, experts):
            self.fused_ep = None

    def _warm_up_finalize(self) -> None:
        """Compile the finalize for GEMM2 rows under 2 GiB, a variant ROCm's
        buffer ops specialize on: at max_num_batched_tokens >= 16K the profile
        run only reaches the larger one, and mid-size prefill chunks would
        compile it while serving. Every route is remote, so nothing is read."""
        device = self.router_bias.device
        hidden_size = self.shared_expert_output_norm.scale.shape[-1]
        rows = torch.zeros(self.top_k, hidden_size, dtype=torch.bfloat16, device=device)
        ids = torch.zeros(1, self.top_k, dtype=torch.int32, device=device)
        self._finalize_routes(
            UnfinalizedMoEOutput(
                gemm2_permuted=rows,
                expert_weights=torch.zeros(1, self.top_k, device=device),
                expanded_idx_to_permuted_idx=ids - 1,
                topk_ids=ids,
            ),
            torch.empty(1, hidden_size, dtype=torch.bfloat16, device=device),
        )

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            rows = tensor_model_parallel_all_reduce(
                pack_routes(routed, permuted_idx, self._tp_shared)
            )
            self._tp_shared = rows[-1]
            routed, permuted_idx = rows[:-1].transpose(0, 1), None
        fused_post_expert_finalize(
            routed,
            routed_experts.expert_output_norm_scale,
            unfinalized.expert_weights,
            self.eps,
            0.0,
            False,
            output,
            topk_ids=unfinalized.topk_ids,
            # The -1/local-slot map, also under AITER's 0/1 expert mask.
            expert_map=routed_experts._expert_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        from .ops.norm import relu2_inplace

        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(relu2_inplace(up))
        return shared

    def _routed_experts(self, x: torch.Tensor) -> torch.Tensor:
        """The routed output of `x` (no sequence parallelism)."""
        router_logits, _ = self.gate(x)
        return self.experts(hidden_states=x, router_logits=router_logits)

    def shared_stream_forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` with the shared expert on the auxiliary stream beside the
        routed experts (inside the `ergo_moe_shared_stream` custom op). The fork
        and join events order every later use on the main stream after the
        shared expert, including under CUDA graph capture."""
        stream = aux_stream()
        n = x.shape[0]
        if n > _SHARED_STREAM_MAX_TOKENS:
            from ..amd.akr_boundary import (
                OVERLAP_SHARED_AR_MIN_ROWS,
                overlap_shared_ar_enabled,
            )

            if n > OVERLAP_SHARED_AR_MIN_ROWS and overlap_shared_ar_enabled():
                shared = self._shared_expert(x)
                from vllm.v1.worker.ubatching import (
                    dbo_current_ubatch_id,
                    dbo_enabled,
                )

                if dbo_enabled():
                    # Launch in-place AR(shared) into a per-ubatch persistent
                    # buffer on DBO's comm_stream WITHOUT yielding (zero
                    # record_stream allocator pinning across 63 layers).
                    from vllm.v1.worker.ubatching import (
                        dbo_switch_to_comm_sync,
                        dbo_switch_to_compute,
                    )

                    dst = _get_prefill_shared_ar_buf(shared, dbo_current_ubatch_id())
                    dst.copy_(shared)
                    dbo_switch_to_comm_sync()
                    _all_reduce_inplace_on_current_stream(dst)
                    dbo_switch_to_compute()
                    routed = self._routed_experts(x)
                    return routed, dst
                if stream is not None:
                    # Copy into a single persistent per-device buffer on main
                    # and run in-place AR on aux_stream alongside routed_experts.
                    # Zero record_stream() -> zero 16 GiB allocator pinning.
                    dst = _get_prefill_shared_ar_buf(shared, 0)
                    dst.copy_(shared)
                    forked, joined = self._shared_events
                    main = torch.cuda.current_stream()
                    forked.record(main)
                    with torch.cuda.stream(stream):
                        forked.wait(stream)
                        _all_reduce_inplace_on_current_stream(dst)
                        joined.record(stream)
                    routed = self._routed_experts(x)
                    joined.wait(main)
                    return routed, dst
                shared = tensor_model_parallel_all_reduce(shared)
                routed = self._routed_experts(x)
                return routed, shared
            return self._routed_experts(x), self._shared_expert(x)
        from ..amd.akr_boundary import (
            OVERLAP_SHARED_AR_MIN_ROWS,
            overlap_shared_ar_enabled,
        )

        overlap_ar = n > OVERLAP_SHARED_AR_MIN_ROWS and overlap_shared_ar_enabled()
        if stream is None:
            shared = self._shared_expert(x)
            if overlap_ar:
                shared = tensor_model_parallel_all_reduce(shared)
            return self._routed_experts(x), shared
        forked, joined = self._shared_events
        main = torch.cuda.current_stream()
        forked.record(main)
        with torch.cuda.stream(stream):
            forked.wait(stream)
            shared = self._shared_expert(x)
            if overlap_ar:
                shared = tensor_model_parallel_all_reduce(shared)
                if not torch.cuda.is_current_stream_capturing():
                    shared.record_stream(main)
            joined.record(stream)
        routed = self._routed_experts(x)
        joined.wait(main)
        return routed, shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies."""
        if self.use_shared_stream:
            return torch.ops.vllm.ergo_moe_shared_stream(x, self.prefix)
        shared = self._shared_expert(x)
        # The hook swaps the partial shared row for the reduced one.
        self._tp_shared = shared if self.tp_experts else None
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits, _ = self.gate(routed_input)
        if self.fused_ep is not None:
            routed = torch.ops.vllm.ergo_fused_ep_moe(
                routed_input, router_logits, self.prefix
            )
        else:
            routed = self.experts(
                hidden_states=routed_input, router_logits=router_logits
            )
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if self.tp_experts:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared


# Decode-size batches (including TP8 c64 K=8 verify batches up to 576 tokens),
# where the shared expert's GEMMs leave the GPU underused; larger batches run
# the two one after the other (or overlap AR(shared) with routed).
_SHARED_STREAM_MAX_TOKENS = 640

# Persistent per-(device, slot) buffer for zero-alloc overlapped prefill
# shared-expert all-reduce. Slot 0 is used outside DBO (and for ubatch 0);
# slot 1 is used for DBO ubatch 1 so in-flight ubatches never alias.
_PREFILL_SHARED_AR_BUFS: dict[tuple[int, int], torch.Tensor] = {}


def _get_prefill_shared_ar_buf(
    shared: torch.Tensor, slot: int = 0
) -> torch.Tensor:
    key = (shared.device.index, slot)
    n, hidden = shared.shape
    buf = _PREFILL_SHARED_AR_BUFS.get(key)
    if (
        buf is None
        or buf.shape[0] < n
        or buf.shape[1] != hidden
        or buf.dtype != shared.dtype
    ):
        buf = torch.empty((n, hidden), dtype=shared.dtype, device=shared.device)
        _PREFILL_SHARED_AR_BUFS[key] = buf
    return buf[:n]


def _all_reduce_inplace_on_current_stream(buf: torch.Tensor) -> None:
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    pynccl = getattr(tp.device_communicator, "pynccl_comm", None)
    if pynccl is not None and not pynccl.disabled:
        pynccl.all_reduce(buf, out_tensor=buf)
    else:
        torch.distributed.all_reduce(buf, group=tp.device_group)


def _ergo_moe_shared_stream(
    x: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    layer: ErgoMoE = get_forward_context().no_compile_layers[layer_name]
    return layer.shared_stream_forward(x)


def _ergo_moe_shared_stream_fake(
    x: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


# Opaque to torch.compile: the two streams stay inside, and the routed experts'
# `moe_forward` no longer declares the boundary's output mutated, which made
# Inductor copy it before every MoE layer.
direct_register_custom_op(
    op_name="ergo_moe_shared_stream",
    op_func=_ergo_moe_shared_stream,
    fake_impl=_ergo_moe_shared_stream_fake,
)
