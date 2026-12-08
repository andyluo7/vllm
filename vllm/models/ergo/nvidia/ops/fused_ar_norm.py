# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 / TP8 all-reduce fused into the Ergo sublayer boundary on ROCm
(amd-kernels, FlyDSL): the row-parallel partials of the branch (and of the
shared expert) are reduced over the TP ranks and normalized in one launch, in
place of an all-reduce per partial and the Triton `ergo_residual_norm`."""

import functools

import torch

from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.utils.torch_utils import direct_register_custom_op

from .norm import _residual_norm_impl


@functools.cache
def amd_kernels_boundary():
    """The amd-kernels package, None when it is not installed."""
    try:
        import amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 as pkg
    except ImportError:
        return None
    return pkg


_COMMS: dict[int, object] = {}
# With the shared expert, the fused call beats the two custom all-reduces and
# the Triton boundary up to 144 rows on 8 x MI350X (1.06-1.48x), not at 288.
# On 4 ranks it wins only from about 18 rows (0.79x at 1 row, 1.07-1.15x at
# 36-72): the custom all-reduce is cheaper there.
_FUSED_MAX_ROWS = 144
_FUSED_MIN_ROWS = {4: 18, 8: 1}


def _comm(device: torch.device):
    """The process' communicator (a collective on first use: every TP rank makes
    its first boundary call in the same order, before graph capture)."""
    comm = _COMMS.get(device.index)
    if comm is None:
        tp = get_tp_group()
        comm = amd_kernels_boundary().ErgoBoundaryComm(
            tp.rank_in_group, tp.cpu_group, device
        )
        _COMMS[device.index] = comm
    return comm


def warm_up(device: torch.device, shared_scale: torch.Tensor, eps: float) -> None:
    """Create the communicator and compile the kernel (a collective: every TP
    rank calls it once, in the same order, before graph capture)."""
    if device.index in _COMMS:
        return
    h = shared_scale.numel()
    x = torch.zeros(1, h, dtype=torch.bfloat16, device=device)
    w = torch.ones(h, dtype=torch.float32, device=device)
    res = torch.zeros(1, h, dtype=torch.float32, device=device)
    _comm(device).allreduce_residual_norm(x, res, w, w, w, w, eps, x.clone(), w)
    torch.accelerator.synchronize()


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
    if _FUSED_MIN_ROWS[get_tp_group().world_size] <= rows <= _FUSED_MAX_ROWS:
        _comm(branch.device).allreduce_residual_norm(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps,
            shared,
            shared_scale,
            residual_out,
            next_input,
        )
        return
    # Larger batches: the separate all-reduces and boundary kernel.
    branch = tensor_model_parallel_all_reduce(branch)
    if shared is not None:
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
    op_name="ergo_allreduce_residual_norm",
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
    torch.ops.vllm.ergo_allreduce_residual_norm(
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
