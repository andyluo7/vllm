# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launch's TP all-reduces of bf16 [S, H] partials over the peer regions
`[src rank][token][hidden]` (tagged pairs). One-shot at a few rows: every rank
pushes its partial to every rank, which sums them in rank order. Two-shot
above (`two_shot`): a rank pushes each column only to the column's owner
(rank col / (H / TP)), which sums the ranks' partials in rank order and pushes
the bf16 sum to every other rank's slot [owner] (free there: the owner pushes
its partial of its own columns only to itself); 2 / 8 of the one-shot's
bytes a link, one hop more. Every rank reads the same bits either way."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import sum_partials
from vllm.models.ergo.amd.mono.common.sync import Addr
from vllm.models.ergo.amd.mono.ops import bf2_f32, traced

H, TP = L.HIDDEN, L.TP
OWN_COLS = H // TP


def two_shot(s):
    return s > 4


def _peer_at(peers, p):
    """`peers[p]` for a traced rank p."""
    v = peers[0].value
    for q in range(1, TP):
        v = (p == q).select(peers[q].value, v)
    return Addr(peers[0].region, peers[0].space, v)


@traced
def push(c, region, t, col, vs):
    """This rank's bf16 partial pair `vs` of (token t, columns col, col + 1)."""
    at = (c["rank"] * c["S"] + t) * H + col
    if fx.const_expr(two_shot(c["S"])):
        c["put_bf"](_peer_at(c["peer"][region], col // OWN_COLS), at, vs)
    else:
        for p in range_constexpr(TP):
            c["put_bf"](c["peer"][region][p], at, vs)


@traced
def reduce(c, region, t, col):
    """The fp32 sum (rank order) of every rank's pair of (token t, columns
    col, col + 1)."""
    s = c["S"]
    own = c["peer"][region + "_own"]

    def pair_of(src):
        return ((src * s + t) * H + col) // 2

    if fx.const_expr(not two_shot(s)):
        return sum_partials(c["poll"], own, pair_of, TP)
    owner = col // OWN_COLS
    lo, hi = fx.Float32(0.0), fx.Float32(0.0)
    if owner == c["rank"]:
        lo, hi = sum_partials(c["poll"], own, pair_of, TP)
        at = (owner * s + t) * H + col
        for p in range_constexpr(TP):
            if p != c["rank"]:
                c["put_bf"](c["peer"][region][p], at, [lo, hi])
    else:
        lo, hi = bf2_f32(c["poll"]([(own, pair_of(owner), 1)])[0][0])
    return lo, hi
