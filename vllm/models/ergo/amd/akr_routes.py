# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes (`kernel_config.amd_kernels`).

- `relu2_norm_experts`: one rank's routed experts with each expert's output
  RMSNorm before the top-k sum (`moe.relu2_norm_experts`), in place of AITER's
  ReLU² stages and the Triton finalize. Whole expert rows (EP) only.
- `fused_ep`: under DP = EP (TP 1), dispatch, the experts and the normalizing
  combine over the EP ranks in one launch per rank
  (`moe.relu2_norm_expert_parallel`), in place of the all-gather and
  reduce-scatter around the experts; steps above `MAX_ROWS` rows on any DP rank
  keep the stock path.
- `allreduce_boundary`: under TP + EP on one DP rank, the TP all-reduce of the
  routed and shared partials inside the post-FFN boundary norm
  (`norm.ergo_boundary_comm`), in place of an all-reduce per partial.

Each call site asks the entry's blocker and runs the stock path where it
declines (logged once).
"""

from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

ROUTES = AmdKernelsRoutes(
    "ergo", ("relu2_norm_experts", "fused_ep", "allreduce_boundary")
)

# Rows per rank of the largest step the collective routes serve.
MAX_ROWS = 1024
