# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sublayer boundary: shared-expert add, post-norm, gated residual mix and
the next projection's input norm in one kernel."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _relu2_inplace_kernel(
    x_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    x = tl.maximum(x, 0.0)
    x = x * x
    tl.store(x_ptr + offs, x.to(x_ptr.dtype.element_ty), mask=mask)


def _relu2_inplace_impl(x: torch.Tensor) -> None:
    n = x.numel()
    if n == 0:
        return
    assert x.is_contiguous()
    block = 2048
    _relu2_inplace_kernel[(triton.cdiv(n, block),)](
        x,
        n,
        BLOCK=block,
        num_warps=4,
    )


def _relu2_inplace_fake(x: torch.Tensor) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_relu2_inplace",
    op_func=_relu2_inplace_impl,
    mutates_args=["x"],
    fake_impl=_relu2_inplace_fake,
)


def relu2_inplace(x: torch.Tensor) -> torch.Tensor:
    """In-place ReLU^2 matching `x.relu_().square_()` in one kernel launch."""
    torch.ops.vllm.ergo_relu2_inplace(x)
    return x


@triton.jit
def _residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    hidden_size,
    eps,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_HIDDEN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    if EVEN_HIDDEN:
        offs = row * BLOCK + cols
        branch = tl.load(branch_ptr + offs).to(tl.float32)
        if HAS_SHARED:
            shared = tl.load(shared_ptr + offs).to(tl.float32)
            shared_scale = tl.load(shared_scale_ptr + cols)
            rms = tl.sqrt(tl.sum(shared * shared, axis=0) / BLOCK + eps)
            shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
            branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
        post_weight = tl.load(post_weight_ptr + cols)
        rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / BLOCK + eps)
        branch = branch * rstd * post_weight
        residual = tl.load(residual_ptr + offs)
        branch_coef = tl.load(branch_coef_ptr + cols)
        residual_coef = tl.load(residual_coef_ptr + cols)
        residual = branch_coef * branch + residual_coef * residual
        tl.store(residual_out_ptr + offs, residual)
        next_weight = tl.load(next_weight_ptr + cols)
        rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / BLOCK + eps)
        tl.store(
            next_input_ptr + offs,
            (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty),
        )
    else:
        mask = cols < hidden_size
        offs = row * hidden_size + cols
        branch = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SHARED:
            shared = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
            rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
            shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
            branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
        post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
        rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
        branch = branch * rstd * post_weight
        residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
        branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
        residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
        residual = branch_coef * branch + residual_coef * residual
        tl.store(residual_out_ptr + offs, residual, mask=mask)
        next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
        rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_size + eps)
        tl.store(
            next_input_ptr + offs,
            (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty),
            mask=mask,
        )


def _residual_norm_impl(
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
    num_tokens, hidden_size = residual.shape
    if num_tokens == 0:
        return
    block = triton.next_power_of_2(hidden_size)
    _residual_norm_kernel[(num_tokens,)](
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        residual_out,
        next_input,
        hidden_size,
        eps,
        HAS_SHARED=shared is not None,
        BLOCK=block,
        EVEN_HIDDEN=(hidden_size == block),
        num_warps=8,
    )


def _residual_norm_op(
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_scale: torch.Tensor | None,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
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
    return residual_out, next_input


def _residual_norm_fake(
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_scale: torch.Tensor | None,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(branch)


# Functional (fresh outputs, nothing mutated): with mutated output arguments,
# a consumer that declares its input mutated (the MoE runner's `moe_forward`)
# made Inductor copy the boundary's output before every MoE layer.
direct_register_custom_op(
    op_name="ergo_residual_norm",
    op_func=_residual_norm_op,
    fake_impl=_residual_norm_fake,
)


def residual_norm(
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
    """One Ergo sublayer boundary, per row and in fp32:

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new fp32 residual and the next projection input in `branch`'s
        dtype.

    """
    assert branch.is_contiguous() and residual.is_contiguous()
    assert shared is None or shared.is_contiguous()
    return torch.ops.vllm.ergo_residual_norm(
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        eps,
    )
