# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `allreduce_boundary`: the TP all-reduce of an MoE layer's routed and
shared partials inside the post-FFN boundary norm, in one amd_kernels launch
(`norm.ergo_boundary_comm`) in place of an all-reduce per partial and the
Triton `ergo_amd_residual_norm`. The post-attention boundary, a single partial,
keeps the all-reduce of `wo`, which the fused kernel does not beat."""

import os

import torch

from vllm.config import ParallelConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.model_executor.amd_kernels_routes import covered
from vllm.utils.torch_utils import direct_register_custom_op

from .akr_routes import MAX_ROWS, ROUTES
from .ops.norm import _residual_norm_impl

_COMMS: dict[int, object] = {}
# Above fused-boundary rows (144), ErgoMoE.shared_stream_forward reduces
# `shared` concurrently with `routed` (on aux_stream for 145..640 decode
# graphs and >640 non-DBO prefill, or on comm_stream under DBO).
OVERLAP_SHARED_AR_MIN_ROWS = 144


def overlap_shared_ar_enabled() -> bool:
    return os.environ.get("VLLM_ROCM_ERGO_OVERLAP_SHARED_AR", "0") == "1"


def fuses(parallel_config: ParallelConfig, hidden: int) -> bool:
    """Whether the MoE layers return their partials for the boundary to
    reduce (decided at construction, the same on every rank)."""
    if (
        not ROUTES.on("allreduce_boundary")
        or parallel_config.tensor_parallel_size == 1
        # whole expert rows per rank, and a TP all-reduce after the experts
        or not parallel_config.enable_expert_parallel
        or parallel_config.use_sequence_parallel_moe
    ):
        return False
    try:
        from amd_kernels.norm import ergo_boundary_comm_blocker
    except ImportError:
        return False

    tp = get_tp_group()
    reason = ergo_boundary_comm_blocker(
        tp.rank_in_group, tp.cpu_group, None, hidden=hidden
    )
    return covered("ergo_boundary_comm", reason)


def warm_up(device: torch.device, hidden: int) -> None:
    """Create the communicator and compile the kernel (a collective: every TP
    rank calls it once, in the same order, before graph capture)."""
    if device.index in _COMMS:
        return
    try:
        from amd_kernels.norm import prepare_ergo_boundary_comm
    except ImportError:
        _COMMS[device.index] = None
        return

    tp = get_tp_group()
    comm = prepare_ergo_boundary_comm(
        tp.rank_in_group, tp.cpu_group, device, hidden=hidden
    )
    if isinstance(comm, str):
        ROUTES.fail("allreduce_boundary", comm)
        _COMMS[device.index] = None
        return
    x = torch.zeros(1, hidden, dtype=torch.bfloat16, device=device)
    w = torch.ones(hidden, dtype=torch.float32, device=device)
    res = torch.zeros(1, hidden, dtype=torch.float32, device=device)
    comm.allreduce_residual_norm(x, res, w, w, w, w, 1e-6, x.clone(), w)
    torch.accelerator.synchronize()
    _COMMS[device.index] = comm


def _ergo_allreduce_residual_norm_impl(
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_scale: torch.Tensor | None,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    residual_out: torch.Tensor,
    next_input: torch.Tensor,
) -> None:
    rows = residual.shape[0]
    if rows == 0:
        return
    comm = _COMMS.get(branch.device.index)
    if comm is not None and rows <= MAX_ROWS:
        from amd_kernels.norm import allreduce_residual_norm_blocker

        args = (branch, residual, post_weight, branch_coef, residual_coef)
        args += (next_weight, eps, shared, shared_scale, residual_out, next_input)
        if covered(
            "allreduce_residual_norm", allreduce_residual_norm_blocker(comm, *args)
        ):
            comm.allreduce_residual_norm(*args)
            return
    branch = tensor_model_parallel_all_reduce(branch)
    if shared is not None and not (
        rows > OVERLAP_SHARED_AR_MIN_ROWS and overlap_shared_ar_enabled()
    ):
        shared = tensor_model_parallel_all_reduce(shared)
    _residual_norm_impl(
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        eps,
        residual_out,
        next_input,
    )


def _ergo_allreduce_residual_norm_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_amd_allreduce_residual_norm",
    op_func=_ergo_allreduce_residual_norm_impl,
    mutates_args=["residual_out", "next_input"],
    fake_impl=_ergo_allreduce_residual_norm_fake,
)


def allreduce_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`residual_norm` of the TP all-reduced `branch` (and `shared`), given
    their unreduced row-parallel partials."""
    branch = branch.contiguous()
    shared = None if shared is None else shared.contiguous()
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    torch.ops.vllm.ergo_amd_allreduce_residual_norm(
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        eps,
        residual_out,
        next_input,
    )
    return residual_out, next_input
