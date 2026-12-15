# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's `amd_kernels` routes (`kernel_config.amd_kernels`).

- `allreduce_boundary`: under TP + EP on one DP rank, the TP all-reduce of the
  routed and shared partials inside the post-FFN boundary norm
  (`norm.ergo_boundary_comm`), in place of an all-reduce per partial.
"""

from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

ROUTES = AmdKernelsRoutes("ergo", ("allreduce_boundary",))

# Rows per rank of the largest step the collective boundary route serves.
MAX_ROWS = 1024
