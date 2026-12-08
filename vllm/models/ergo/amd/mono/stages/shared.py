# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP-sharded shared expert: `up` (this rank's 1024 rows, K 8192 in two
halves) -> bf16, relu2 in fp32 -> bf16 HS, then `down` (8192 rows, K 1024)
-> bf16 partial -> every rank's AR2. Its output norm runs after the
all-reduce (`boundary.stage_ffn_boundary`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import row_sum
from vllm.models.ergo.amd.mono.ops import CM_DEV, bf16_pair, bf16_round, rsrc, traced
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import gemv

H, SI, ROWS = L.HIDDEN, L.SI, L.ROWS
UP_PARTS = 2
UP_K = H // UP_PARTS
UP_TASKS = SI // ROWS * UP_PARTS  # 128
UP_GROUPS = SI // ROWS  # 64
DOWN_TASKS = H // ROWS  # 512


def up_loads(c, task):
    rg, h = task // UP_PARTS, task % UP_PARTS
    return gemv.loads(
        c["lane"], c["wave"], c["args"]["w_su"], rg * ROWS, UP_K, ldk=H, k0=h * UP_K
    )


@traced
def stage_up(c, task, ops):
    """Up task (row group rg, K half h) on x (XBUF): half 1 puts fp32
    partials to SPART; half 0 adds them, rounds to bf16 (the GEMM's output),
    relu2 in fp32 -> bf16 HS, then HSF rg."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    rg, h = task // UP_PARTS, task % UP_PARTS
    acc = gemv.mfmas_global(lane, wave, c["xbuf"], H, h * UP_K, UP_K, s, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if h > 0:  # noqa: SIM102
        if tid < ROWS * s:
            r, t = tid % ROWS, tid // ROWS
            c["put"](c["spart"], (rg * s + t) * ROWS + r, row_sum(red, r, t))
    if h == 0:
        if tid < (ROWS // 2) * s:
            rp, t = tid % (ROWS // 2), tid // (ROWS // 2)
            got = c["poll"](
                [(c["spart"], (rg * s + t) * ROWS + 2 * rp + d, 1) for d in range(2)]
            )
            vs = []
            for d in range_constexpr(2):
                v = bf16_round(row_sum(red, 2 * rp + d, t) + got[d][0].bitcast(fx.Float32))
                v = fx.max(v, fx.Float32(0.0))
                vs.append(v * v)
            bo.buffer_store(
                bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                rsrc(c["hs"]),
                (t * SI + rg * ROWS + 2 * rp) // 2,
                cache_modifier=CM_DEV,
            )
        c["publish"](c["hsf"], rg, 1, tid == 0)
    gpu.barrier()


def down_loads(c, rgd):
    return gemv.loads(c["lane"], c["wave"], c["args"]["w_sd"], rgd * ROWS, SI)


@traced
def wait_hs(c):
    if c["tid"] < UP_GROUPS:
        c["poll"]([(c["hsf"], c["tid"], 1)])
    gpu.barrier()


@traced
def stage_down(c, rgd, ops):
    """Down rows 16 rgd .. on HS -> bf16 partials -> every rank's AR2."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    acc = gemv.mfmas_global(lane, wave, c["hs"], SI, 0, SI, s, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < s * (ROWS // 2):
        i, rp = tid // (ROWS // 2), tid % (ROWS // 2)
        v0 = bf16_round(row_sum(red, 2 * rp, i))
        v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
        AR.push(c, "ar2", i, rgd * ROWS + 2 * rp, [v0, v1])
    gpu.barrier()
