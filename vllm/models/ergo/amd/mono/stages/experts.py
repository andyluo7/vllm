# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This rank's routed experts (EP: whole experts, the union U of its picked
ones) on the scaled MFMA, MXFP8 activations x MXFP4 weights, with Ergo's
per-expert output RMSNorm, as amd-kernels' single-rank experts compute them:

    ug      (|U| x 128 tasks, every CTA): 32 intermediate columns of a slot's
            expert, K 8192 split over 4 wave pairs, against every token's
            MXFP8 x in LDS; relu2 in fp32, MXFP8 (a 32-column block) -> the
            pick's INTER row and e8m0 word (INTERS), then UGF
    down    (512 x 16 hidden rows, two a CTA): every slot's w2 rows, K 4096
            split over the 8 waves, against its picks' INTER -> bf16 y in LDS;
            the CTA's partial sum of squares a pick -> SSQE
    enorm   (a CTA a pick): the 256 partials in CTA order -> RSTD
    combine (the CTA's rows): bf16(y rstd scale_e) x the route weight, summed
            in top-k order (fp32) -> bf16 partial -> every rank's AR3

A pick is a route (t, k) to this rank, numbered t TOPK + k."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, THREADS, WAVES, row_sum
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    hw_rsq,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages.boundary import e8m0, fp8x2
from vllm.models.ergo.amd.mono.stages.route import pick_weight

H, I, TOPK, LOCAL = L.HIDDEN, L.INTER, L.TOPK, L.LOCAL
ROWS, MAXT = L.ROWS, L.MAX_TOKENS
UG_COLS = 32  # intermediate columns an ug task: one MX block
UG_GROUPS = I // UG_COLS  # 128
UG_STEPS = H // L.FP4_STEP // 4  # 16: a wave's K quarter of w1
DN_STEPS = I // L.FP4_STEP // WAVES  # 4: a wave's K eighth of w2
DOWN_TASKS = H // ROWS  # 512
XQ_PITCH = H + 16  # bytes of a token's MXFP8 x row in LDS
INTERS_WORDS = I // 32  # e8m0 words of a pick's INTER row


def xq_lds_words(s):
    """LDS words of every token's MXFP8 x: the code rows, then the e8m0 rows."""
    return (s * XQ_PITCH + s * (H // 32)) // 4


def y_lds_floats():
    """LDS floats of the CTA's y: [slot][row group 2][16 rows][16 tokens]."""
    return LOCAL * 2 * ROWS * MAXT


def mfma_a4b8(a, b, acc, sa, sb):
    """acc + A B^T over 128 K: A a lane's 16 B of e2m1 (4 i32), B its 32 B of
    e4m3 (8 i32), `sa` / `sb` their e8m0 codes."""
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                fx.Vector(a).ir_value(),
                fx.Vector(b).ir_value(),
                fx.Vector(acc).ir_value(),
                4,
                0,
                0,
                fx.Int32(sa).ir_value(),
                0,
                fx.Int32(sb).ir_value(),
            ],
        )
    )


def _ld4(r, dword, cm=0, mask=None):
    return fx.Vector(
        bo.buffer_load(r, dword, vec_width=4, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _ld1(r, dword, cm=0, mask=None):
    return fx.Int32(
        bo.buffer_load(r, dword, vec_width=1, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _code(word, byte):
    return (word >> (8 * byte)) & 0xFF


# ---------------------------------------------------------------- x in LDS
@traced
def xq_to_lds(c):
    """Every token's MXFP8 x (XQ codes, XQS words; device scope) -> LDS."""
    s, tid, xl = c["S"], c["tid"], c["xq_lds"]
    n4 = s * H // 16
    r_x = rsrc(c["xq"], s * H)
    for i in range_constexpr((n4 + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n4 - 1)
        t, q = e // (H // 16), e % (H // 16)
        v = _ld4(r_x, t * (H // 4) + 4 * q, CM_DEV)
        if tid + THREADS * i < n4:
            fx.ptr_store(v, xl + (t * XQ_PITCH // 4 + 4 * q))
    ns = s * H // 32 // 4
    for i in range_constexpr((ns + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, ns - 1)
        v = _ld1(rsrc(c["xqs"], s * H // 32), e, CM_DEV)
        if tid + THREADS * i < ns:
            fx.ptr_store(v, xl + (s * XQ_PITCH // 4 + e))
    gpu.barrier()


# ---------------------------------------------------------------- ug
def _expert(rt, u):
    """Slot u's local expert, clamped into the rank's experts: a prefetch past
    the union (or into an empty one) still reads inside the weights."""
    u = fx.min(fx.max(u, 0), LOCAL - 1)
    return uniform(fx.min(fx.max(fx.ptr_load(rt["expert"] + u), 0), LOCAL - 1))


def ug_loads(c, task):
    """Task `task`'s w1 operands for this wave (row group 2 g + wave % 2, K
    quarter wave / 2) and its scale words (a word two steps)."""
    lane, wave, a, rt = c["lane"], c["wave"], c["args"], c["rt"]
    u, g = task // UG_GROUPS, task % UG_GROUPS
    e = _expert(rt, u)
    nw = L.w1_expert_bytes()
    # bounded: a stray offset reads zeros, never past the weights
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], LOCAL * I * (H // 32))
    rg = 2 * g + wave % 2
    st0 = (wave // 2) * UG_STEPS
    tiles = [
        _ld4(r_w, L.fp4_tile_dword(rg, H, st0 + i, lane), CM_NT)
        for i in range(UG_STEPS)
    ]
    words = [
        _ld1(r_s, L.scale_dword(e, I, H, rg, st0 + 2 * i, lane))
        for i in range(UG_STEPS // 2)
    ]
    return tiles, words


@traced
def ug_task(c, task, ops):
    """Task (slot u, column group g): the gate rows x every token's x ->
    relu2 -> MXFP8 -> INTER / INTERS of each pick of u's expert, then UGF."""
    s, tid, lane, wave, red, rt = c["S"], c["tid"], c["lane"], c["wave"], c["red"], c["rt"]
    tiles, words = ops
    u, g = task // UG_GROUPS, task % UG_GROUPS
    gg, t = lane // 16, fx.min(lane % 16, s - 1)
    st0 = (wave // 2) * UG_STEPS
    xl = c["xq_lds"]
    sbase = s * XQ_PITCH // 4
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(UG_STEPS):
        st = st0 + i
        at = (t * XQ_PITCH + st * 128 + 16 * gg) // 4
        lo = fx.Vector(fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32)))
        hi = fx.Vector(fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32)))
        xb = fx.Vector.from_elements([lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32)
        sb = _code(fx.ptr_load(xl + (sbase + t * (H // 128) + st)), gg)
        sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
        acc = mfma_a4b8(tiles[i], xb, acc, sa, sb)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    # thread: token tid / 32, column tid % 32 (row group h = column / 16)
    ti = tid // 32
    col = tid % 32
    v = fx.Float32(0.0)
    for kq in range_constexpr(4):
        v = v + _red_at(red, 2 * kq + col // 16, col % 16, fx.min(ti, s - 1))
    v = fx.max(v, fx.Float32(0.0))
    v = v * v
    amax = v
    for off in range_constexpr(5):
        amax = xred(amax, 1 << off, fx.max)
    code = e8m0(amax)
    pair = fp8x2(v, xshfl(v, 1), code)
    word = pair | (xshfl(pair, 2) << 16)
    k = fx.ptr_load(rt["kof"] + (fx.min(u, LOCAL - 1) * MAXT + fx.min(ti, s - 1)))
    if (ti < s) & (k >= 0):
        pick = ti * TOPK + k
        if col % 4 == 0:
            bo.buffer_store(word, rsrc(c["inter"], s * TOPK * I), (pick * I + g * UG_COLS + col) // 4, cache_modifier=CM_DEV)
        if col == 0:
            bo.buffer_store(code, rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4), pick * INTERS_WORDS + g, cache_modifier=CM_DEV)
    c["publish"](c["ugf"], task, 1, tid == 0)


def _red_at(red, w, r, t):
    """Row r, token t of wave w's MFMA tile in `red`."""
    return fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))


@traced
def run_ug(c, nu):
    """The union's ug tasks over every CTA, from CTA 255 down; the next task's
    weights in flight under this one's MFMAs (the first ones under the x copy
    into LDS)."""
    total = nu * UG_GROUPS
    last = total - 1
    task = BLOCKS - 1 - c["bid"]
    ops = ug_loads(c, fx.max(fx.min(task, last), 0))
    xq_to_lds(c)
    while task < total:
        nxt = ug_loads(c, fx.max(fx.min(task + BLOCKS, last), 0))
        ug_task(c, task, ops)
        ops = nxt
        task = task + BLOCKS


# ---------------------------------------------------------------- down
@traced
def wait_ug(c, nu):
    """Every ug task's UGF."""
    total = nu * UG_GROUPS
    for i in range_constexpr(LOCAL * UG_GROUPS // THREADS):
        j = c["tid"] + THREADS * i
        if j < total:
            c["poll"]([(c["ugf"], j, 1)])
    gpu.barrier()


def down_loads(c, rgd, u):
    """Slot u's operands for this wave's K eighth: w2 rows 16 rgd .. (tiles,
    scale words) and its picks' INTER (a lane's token, the e4m3 operand and
    its e8m0 word; zeros for a token without a pick of u)."""
    s, lane, wave, a, rt = c["S"], c["lane"], c["wave"], c["args"], c["rt"]
    e = _expert(rt, u)
    nw = L.w2_expert_bytes()
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], LOCAL * H * (I // 32))
    st0 = wave * DN_STEPS
    tiles = [_ld4(r_w, L.fp4_tile_dword(rgd, I, st0 + i, lane), CM_NT) for i in range(DN_STEPS)]
    words = [_ld1(r_s, L.scale_dword(e, H, I, rgd, st0 + 2 * i, lane)) for i in range(DN_STEPS // 2)]
    gg, t = lane // 16, fx.min(lane % 16, s - 1)
    k = fx.ptr_load(rt["kof"] + (fx.min(fx.max(u, 0), LOCAL - 1) * MAXT + t))
    live = (k >= 0) & (lane % 16 < s)
    pick = t * TOPK + fx.max(k, 0)
    # bounded: a masked load reads zeros only inside a bounded descriptor
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)
    xs = []
    for i in range(DN_STEPS):
        at = (pick * I + (st0 + i) * 128 + 16 * gg) // 4
        lo = _ld4(r_i, at, CM_DEV, live)
        hi = _ld4(r_i, at + 16, CM_DEV, live)
        sb = _ld1(r_is, pick * INTERS_WORDS + 4 * (st0 + i) + gg, CM_DEV, live)
        xs.append((lo, hi, sb))
    return tiles, words, xs


@traced
def down_slot(c, rgd, part, u, ops):
    """Hidden rows 16 rgd .. of slot u (`ops`: `down_loads`): w2 x its picks'
    INTER -> bf16 y -> LDS y[u][part]; returns this thread's (token tid / 16 's)
    sum of squares over the 16 rows (thread tid: token tid / 16, row tid %
    16)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    tiles, words, xs = ops
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(DN_STEPS):
        lo, hi, sb = xs[i]
        xb = fx.Vector.from_elements([lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32)
        sa = _code(words[i // 2], (i % 2) * 2 + rgd % 2)
        acc = mfma_a4b8(tiles[i], xb, acc, sa, sb)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    sq = fx.Float32(0.0)
    if tid < ROWS * MAXT:
        tt, r = tid // ROWS, tid % ROWS
        y = bf16_round(row_sum(red, r, fx.min(tt, s - 1)))
        fx.ptr_store(y, c["y_lds"] + (((u * 2 + part) * ROWS + r) * MAXT + tt))
        sq = y * y
    gpu.barrier()
    return sq


@traced
def run_down(c, nu):
    """Both row groups of this CTA over every slot, (part, slot) in turn with
    the next pair's weights in flight; each pick's partial sum of squares over
    the CTA's 32 rows -> SSQE[pick][CTA]."""
    s, tid, bid, rt = c["S"], c["tid"], c["bid"], c["rt"]
    n = 2 * nu
    i = fx.Int32(0)
    ops = down_loads(c, bid, 0)
    while i < n:
        part = i // nu
        u = i - part * nu
        rgd = bid + BLOCKS * part
        j = fx.min(i + 1, n - 1)
        pn = j // nu
        nxt = down_loads(c, bid + BLOCKS * pn, j - pn * nu)
        sq = down_slot(c, rgd, part, u, ops)
        # the 16 rows of a token are 16 adjacent lanes
        for off in range_constexpr(4):
            sq = xred(sq, 1 << off, lambda a, b: a + b)
        if (tid < ROWS * MAXT) & (tid % ROWS == 0):
            at = c["ssq_lds"] + (u * MAXT + tid // ROWS)
            prev = fx.ptr_load(at)
            fx.ptr_store((part == 0).select(sq, prev + sq), at)
        ops = nxt
        i = i + 1
    gpu.barrier()
    # every pick of a slot's tokens: its CTA partial -> SSQE
    for q in range_constexpr(LOCAL * MAXT // THREADS):
        jj = tid + THREADS * q
        u, tt = jj // MAXT, jj % MAXT
        if (u < nu) & (tt < s):
            k = fx.ptr_load(rt["kof"] + (u * MAXT + tt))
            if k >= 0:
                v = fx.ptr_load(c["ssq_lds"] + (u * MAXT + tt))
                c["put"](c["ssqe"], (tt * TOPK + k) * BLOCKS + bid, v)


@traced
def stage_enorm(c):
    """CTA p < S TOPK: pick p's 256 partials in CTA order -> its rstd -> RSTD p
    (picks to other ranks skipped)."""
    s, tid, lane, wave, red, rt = c["S"], c["tid"], c["lane"], c["wave"], c["red"], c["rt"]
    p = c["bid"]
    t, k = p // TOPK, p % TOPK
    le = fx.ptr_load(rt["route"] + (fx.min(t, s - 1) * 2 * TOPK + k)) - c["rank"] * LOCAL
    if (p < s * TOPK) & (le >= 0) & (le < LOCAL):
        v = fx.Float32(0.0)
        if tid < BLOCKS:
            v = c["poll"]([(c["ssqe"], p * BLOCKS + tid, 1)])[0][0].bitcast(fx.Float32)
        v = wave_sum(v)
        if lane == 0:
            fx.ptr_store(v, red + wave)
        gpu.barrier()
        if tid == 0:
            tot = fx.ptr_load(red + 0)
            for w in range_constexpr(1, BLOCKS // 64):
                tot = tot + fx.ptr_load(red + w)
            c["put"](c["rstd"], p, hw_rsq(tot * fx.Float32(1.0 / H) + fx.Float32(c["eps"])))
        gpu.barrier()


@traced
def stage_combine(c):
    """The CTA's rows (two row groups): bf16(y rstd scale_e) x the route
    weight, summed over each token's local picks in top-k order -> bf16
    partials -> every rank's AR3 (zeros for a token with no local pick)."""
    s, tid, bid, rt = c["S"], c["tid"], c["bid"], c["rt"]
    a = c["args"]
    # every local pick's rstd -> LDS
    if tid < s * TOPK:
        t, k = tid // TOPK, tid % TOPK
        le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - c["rank"] * LOCAL
        if (le >= 0) & (le < LOCAL):
            r = c["poll"]([(c["rstd"], tid, 1)])[0][0]
            fx.ptr_store(r.bitcast(fx.Float32), c["rstd_lds"] + tid)
    gpu.barrier()
    for part in range_constexpr(2):
        rgd = bid + BLOCKS * part
        if tid < (ROWS // 2) * s:
            t, rp = tid // (ROWS // 2), tid % (ROWS // 2)
            acc = [fx.Float32(0.0), fx.Float32(0.0)]
            for k in range_constexpr(TOPK):
                le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - c["rank"] * LOCAL
                loc = (le >= 0) & (le < LOCAL)
                lec = fx.min(fx.max(le, 0), LOCAL - 1)
                u = fx.ptr_load(rt["flag"] + lec)
                r = fx.ptr_load(c["rstd_lds"] + (t * TOPK + k))
                wt = pick_weight(c, t, k)
                for d in range_constexpr(2):
                    row = 2 * rp + d
                    y = fx.ptr_load(c["y_lds"] + (((u * 2 + part) * ROWS + row) * MAXT + t))
                    sc = fx.Float32(
                        bo.buffer_load(
                            rsrc(a["enorm"], LOCAL * H * 4), lec * H + rgd * ROWS + row, vec_width=1, dtype=T.f32
                        )
                    )
                    term = bf16_round(y * r * sc) * wt
                    acc[d] = loc.select(acc[d] + term, acc[d])
            v0, v1 = bf16_round(acc[0]), bf16_round(acc[1])
            AR.push(c, "ar3", t, rgd * ROWS + 2 * rp, [v0, v1])
    gpu.barrier()

