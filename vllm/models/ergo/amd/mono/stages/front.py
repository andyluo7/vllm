# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The next layer's attention front at the end of the launch: its wqkv GEMV on
`out` (bf16, fp32 accumulation, K split 2, on the front tasks), then a task a
head: the per-head q / k RMSNorm and, on sliding-window layers, the
interleaved RoPE, in fp32 with `ops/attention.py`'s roundings -> `q_out`,
`k_out`, `v_out`, the next attention's inputs.

    gemv   (CTAs F0 .. N0 - 1): 16 qkv rows x K half; half 1 puts its fp32
           partials (FPART), half 0 adds them, rounds to bf16 -> FQKV
    heads  (CTAs N0 ..): a wave a token, two elements a lane (an interleaved
           RoPE pair) -> the outputs
"""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import WAVES, row_sum
from vllm.models.ergo.amd.mono.ops import (
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    st,
    traced,
    wave_sum,
)
from vllm.models.ergo.amd.mono.stages import gemv

H, ROWS, D = L.HIDDEN, L.ROWS, L.HEAD_DIM
QH = L.HEADS // L.TP  # 8 q heads a rank
KVH = L.KV_HEADS // L.TP  # 1 kv head a rank
QKV_ROWS = (QH + 2 * KVH) * D  # 1280
GROUPS = QKV_ROWS // ROWS  # 80
PARTS = 2
PART_K = H // PARTS
TASKS = GROUPS * PARTS  # 160
HEADS = QH + 2 * KVH  # 10: q heads, k, v
F0 = L.NRED  # the GEMV tasks' CTAs: 64 .. 223
N0 = F0 + TASKS  # the head tasks' CTAs: 224 .. 233


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def loads(c, task):
    """GEMV task (row group g, K half q): this wave's wqkv rows."""
    g, q = task // PARTS, task % PARTS
    return gemv.loads(
        c["lane"], c["wave"], c["args"]["w_qkv"], g * ROWS, PART_K, ldk=H, k0=q * PART_K
    )


@traced
def wait_out(c):
    """Every boundary task's OUTF: `out` is complete."""
    if c["tid"] < L.NRED:
        c["poll"]([(c["outf"], c["tid"], 1)])
    gpu.barrier()


@traced
def stage_gemv(c, task, ops):
    """GEMV task (g, q) on `out`'s K half q (device scope)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    g, q = task // PARTS, task % PARTS
    acc = gemv.mfmas_global(lane, wave, c["args"]["out"], H, q * PART_K, PART_K, s, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < ROWS * s:
        r, t = tid % ROWS, tid // ROWS
        v = row_sum(red, r, t)
        if q == 1:
            c["put"](c["fpart"], (g * s + t) * ROWS + r, v)
        if q == 0:
            got = c["poll"]([(c["fpart"], (g * s + t) * ROWS + r, 1)])
            v = bf16_round(v + f32_of(got[0][0]))
            c["put"](c["fqkv"], t * QKV_ROWS + g * ROWS + r, v)
    gpu.barrier()


@traced
def stage_head(c, h):
    """Head task h (q heads, then k, then v) over every token."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    is_q, is_k = h < QH, h == QH
    w = is_q.select(a["q_norm_w"], a["k_norm_w"])
    w0, w1 = (v for v in ld(w, 2 * lane, fx.Float32, 2))
    rope = fx.Int32(a["rope"]) != 0
    for p in range_constexpr(-(-s // WAVES)):
        t = wave + WAVES * p
        if t < s:
            got = c["poll"]([(c["fqkv"], t * QKV_ROWS + h * D + 2 * lane, 2)])
            x0, x1 = f32_of(got[0][0]), f32_of(got[0][1])
            r = hw_rsq(wave_sum(x0 * x0 + x1 * x1) * fx.Float32(1.0 / D) + fx.Float32(c["eps"]))
            n0, n1 = bf16_round(x0 * r * w0), bf16_round(x1 * r * w1)
            pos = ld(a["positions"], 2 * t, fx.Int32)
            cs = ld(a["cos_sin"], pos * D + lane, fx.Float32)
            sn = ld(a["cos_sin"], pos * D + D // 2 + lane, fx.Float32)
            cs, sn = rope.select(cs, fx.Float32(1.0)), rope.select(sn, fx.Float32(0.0))
            y0, y1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
            # v: the GEMV's bf16 values as they are
            y0, y1 = (is_q | is_k).select(y0, x0), (is_q | is_k).select(y1, x1)
            pair = bf16_pair(y0, y1).bitcast(fx.Int32)
            if is_q:
                st(a["q_out"], ((t * QH + h) * D + 2 * lane) // 2, pair)
            if is_k:
                st(a["k_out"], (t * D + 2 * lane) // 2, pair)
            if ~(is_q | is_k):
                st(a["v_out"], (t * D + 2 * lane) // 2, pair)
