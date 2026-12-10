# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo layer launch on 8 gfx950 GPUs (torchrun --nproc-per-node 8) against
a torch reference on random weights at Ergo's TP8 + EP8 shapes.

    torchrun --nproc-per-node 8 check_layer.py --upto all --widths 1 5 16
"""

import argparse
import datetime
import os
import time

import torch
import torch.distributed as dist

from vllm.models.ergo.amd.mono import layer as K
from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.common import guard
from vllm.models.ergo.amd.mono.common.peer import PeerBuffer
from vllm.models.ergo.amd.mono.common.precompile import compile_only

TP = int(os.environ.get("WORLD_SIZE", str(L.TP)))
H, E, TOPK, I = L.HIDDEN, L.EXPERTS, L.TOPK, L.INTER
CORE, LOCAL, SI = L.core(TP), L.local(TP), L.si(TP)
QH, KVH, QKV = L.qh(TP), L.kvh(TP), L.qkv_rows(TP)
EPS = 1e-12
BF, F32 = torch.bfloat16, torch.float32

rank = int(os.environ["RANK"])
torch.cuda.set_device(rank)
DEV = torch.device("cuda", rank)
dist.init_process_group("gloo", timeout=datetime.timedelta(hours=1))
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def log(msg):
    if rank == 0:
        print(msg, flush=True)


def rnd(seed, shape, scale=1.0, dtype=F32):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(shape, generator=g, device=DEV) * scale).to(dtype)


def rbytes(seed, shape, lo=0, hi=256):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randint(lo, hi, shape, generator=g, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )


def dequant_mxfp4(codes, scales):
    lut = torch.cat([_GRID, -_GRID]).to(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)


def quantize_mxfp8(x):
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0)
    return codes.reshape(m, k).to(torch.float8_e4m3fn), e.to(torch.uint8)


def dequant_mxfp8(codes, scales):
    m, k = codes.shape
    v = codes.float().reshape(m, k // 32, 32)
    return (v * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).reshape(m, k)


def gather_sum(part):
    """bf16 of every rank's bf16 `part` summed in rank order (fp32)."""
    parts = [torch.empty_like(part.cpu()) for _ in range(TP)]
    dist.all_gather(parts, part.cpu())
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.to(BF).float().to(DEV)


def rms(x):
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def make_weights(hot=0):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    w = {
        "w_o": rnd(100 + rank, (H, CORE), 0.03, BF),
        "post_attn_w": 1 + rnd(1, (H,), 0.1),
        "attn_bc": torch.sigmoid(rnd(2, (H,))),
        "attn_rc": torch.sigmoid(rnd(3, (H,))),
        "ffn_w": 1 + rnd(4, (H,), 0.1),
        "w_gate": rnd(5, (E, H), 0.02, BF),
        # `hot`: that many experts (spread over the ranks) win most picks, as
        # real routing concentrates on fewer experts than uniform
        "router_bias": rnd(6, (E,), 0.02)
        + (hot > 0) * (torch.arange(E, device=DEV) % max(1, E // max(hot, 1)) == 0),
        "w_su": rnd(200 + rank, (SI, H), 0.02, BF),
        "w_sd": rnd(300 + rank, (H, SI), 0.02, BF),
        "enorm": 1 + rnd(400 + rank, (LOCAL, H), 0.1),
        "shared_scale": 1 + rnd(7, (H,), 0.1),
        "post_ffn_w": 1 + rnd(8, (H,), 0.1),
        "ffn_bc": torch.sigmoid(rnd(9, (H,))),
        "ffn_rc": torch.sigmoid(rnd(10, (H,))),
        "next_w": 1 + rnd(11, (H,), 0.1),
        # the next layer's attention front
        "w_qkv": rnd(900 + rank, (QKV, H), 0.02, BF),
        "q_norm_w": 1 + rnd(12, (L.HEAD_DIM,), 0.1),
        "k_norm_w": 1 + rnd(13, (L.HEAD_DIM,), 0.1),
        "cos_sin": _cos_sin(),
    }
    w1 = rbytes(500 + rank, (LOCAL, I, H // 2))
    w1s = rbytes(600 + rank, (LOCAL, I, H // 32), 119, 122)
    w2 = rbytes(700 + rank, (LOCAL, H, I // 2))
    w2s = rbytes(800 + rank, (LOCAL, H, I // 32), 119, 122)
    w["ref"] = (w1, w1s, w2, w2s)
    w["w13"] = shuffle_weight_a16w4(w1, 16, False).contiguous()
    w["w13s"] = shuffle_scale_a16w4(w1s.reshape(-1, H // 32), LOCAL, False).contiguous()
    w["w2"] = shuffle_weight_a16w4(w2, 16, False).contiguous()
    w["w2s"] = shuffle_scale_a16w4(w2s.reshape(-1, I // 32), LOCAL, False).contiguous()
    return w


MAX_POS = 4096


def _cos_sin():
    d = L.HEAD_DIM
    inv = 1.0 / (1e6 ** (torch.arange(0, d, 2, device=DEV, dtype=F32) / d))
    f = torch.arange(MAX_POS, device=DEV, dtype=F32)[:, None] * inv[None]
    return torch.cat([f.cos(), f.sin()], -1).contiguous()


def front_reference(w, out, positions, rope):
    """q, k, v of the next layer from the launch's own `out`
    (`ops/attention.py`'s qk_norm_rope numerics)."""
    d = L.HEAD_DIM
    qkv = (out.float() @ w["w_qkv"].float().t()).to(BF).float()
    heads = qkv.view(-1, QH + 2 * KVH, d)
    qk = heads[:, : QH + KVH]
    wts = torch.stack([w["q_norm_w"]] * QH + [w["k_norm_w"]] * KVH)
    n = (qk * torch.rsqrt(qk.square().mean(-1, keepdim=True) + EPS) * wts).to(BF).float()
    if rope:
        cs = w["cos_sin"][positions]
        c, sn = cs[:, None, : d // 2], cs[:, None, d // 2 :]
        x0, x1 = n[..., 0::2], n[..., 1::2]
        n = torch.stack([x0 * c - x1 * sn, x1 * c + x0 * sn], -1).flatten(-2)
    n = n.to(BF)
    return (
        n[:, :QH].reshape(-1, QH * d),
        n[:, QH : QH + KVH].reshape(-1, KVH * d),
        heads[:, QH + KVH :].to(BF).reshape(-1, KVH * d),
    )


def make_inputs(s, seed):
    return {"core": rnd(seed * 1000 + rank, (s, CORE), 1.0, BF),
            "residual": rnd(seed * 1000 + 99, (s, H), 1.0)}  # fmt: skip


def reference(w, x):
    s = x["residual"].shape[0]
    out = {}
    branch = gather_sum((x["core"].float() @ w["w_o"].float().t()).to(BF))
    b = branch * rms(branch) * w["post_attn_w"]
    res1 = w["attn_bc"] * b + w["attn_rc"] * x["residual"]
    xb = (res1 * rms(res1) * w["ffn_w"]).to(BF)
    out |= {"res1": res1, "xbuf": xb}
    out["xq"], out["xqs"] = quantize_mxfp8(xb)
    logits = xb.float() @ w["w_gate"].float().t()
    out["rlog"] = logits
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + w["router_bias"], TOPK, dim=-1).indices
    wts = scores.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * L.ROUTED_SCALE
    out["ids"] = ids
    up = (xb.float() @ w["w_su"].float().t()).to(BF).float()
    hs = torch.relu(up).square().to(BF)
    out["hs"] = hs
    shared = gather_sum((hs.float() @ w["w_sd"].float().t()).to(BF))
    xq = dequant_mxfp8(out["xq"], out["xqs"])
    out["routed_part"] = _ordered_routed(w, xq, ids, wts, s)
    routed = gather_sum(out["routed_part"])
    sh = (shared * rms(shared) * w["shared_scale"]).to(BF).float()
    br = (routed + sh).to(BF).float()
    b = br * rms(br) * w["post_ffn_w"]
    res_out = w["ffn_bc"] * b + w["ffn_rc"] * res1
    out["res_out"] = res_out
    out["out"] = (res_out * rms(res_out) * w["next_w"]).to(BF)
    return out


def _ordered_routed(w, xq, ids, wts, s):
    w1, w1s, w2, w2s = w["ref"]
    slots = {}
    for le in range(LOCAL):
        e = rank * LOCAL + le
        t, k = torch.nonzero(ids == e, as_tuple=True)
        if t.numel() == 0:
            continue
        g = xq[t] @ dequant_mxfp4(w1[le], w1s[le]).t()
        q = dequant_mxfp8(*quantize_mxfp8(torch.relu(g).square()))
        y = (q @ dequant_mxfp4(w2[le], w2s[le]).t()).to(BF).float()
        sl = (y * rms(y) * w["enorm"][le]).to(BF).float()
        for j in range(t.numel()):
            slots[(int(t[j]), int(k[j]))] = sl[j]
    part = torch.zeros(s, H, device=DEV)
    for t in range(s):
        for k in range(TOPK):
            if (t, k) in slots:
                part[t] = part[t] + slots[(t, k)] * wts[t, k]
    return part.to(BF)


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    if a.norm() == 0 and b.norm() == 0:
        return 1.0
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def all_ok(flag):
    t = torch.tensor([0 if flag else 1])
    dist.all_reduce(t)
    return int(t) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upto", default="all")
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 5, 16])
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--nostop", action="store_true", help="report failed waits")
    ap.add_argument("--timeline", action="store_true", help="stage stamps (rank 0)")
    ap.add_argument("--hot", type=int, default=0, help="experts favored by the router")
    ap.add_argument("--front", action="store_true", help="the next attention front")
    ap.add_argument("--rope", action="store_true", help="... of a sliding-window layer")
    ap.add_argument("--kv", type=int, default=0, help="k / v into a cache: 1 bf16, 2 fp8")
    args = ap.parse_args()

    group = dist.new_group(backend="gloo")
    peer = PeerBuffer(K.peer_buffer_bytes(TP), group, rank, TP, DEV)
    if not os.environ.get("NOARM"):
        K.arm_peer_regions(peer)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    epoch = torch.zeros(guard.GUARD_WORDS + K.BLOCKS, dtype=torch.int32, device=DEV)
    ticks = guard.deadline_ticks(float(os.environ.get("DEADLINE_S", "20")))
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    w = make_weights(args.hot)
    tensors = {n: w[n] for n in K.ABI if n in w}
    ok_all = True
    blocks, bs = 64, 16
    for s in args.widths:
        key = K.LayerBuild(
            tokens=s, tp=TP, kv_block_size=bs, upto=args.upto, stop=not args.nostop,
            timeline=args.timeline,
        )
        lay = K.scratch_layout(s, TP)
        scratch = torch.zeros(K.scratch_bytes(lay), dtype=torch.uint8, device=DEV)
        compile_only(K.build_layer(key))
        for step in range(args.steps):
            x = make_inputs(s, 7 * s + step)
            tensors |= x
            tensors["out"] = torch.zeros(s, H, dtype=BF, device=DEV)
            tensors["res_out"] = torch.zeros(s, H, dtype=F32, device=DEV)
            g = torch.Generator(device=DEV).manual_seed(s * 31 + step)
            tensors["positions"] = torch.randint(0, MAX_POS, (s,), generator=g, device=DEV)
            for n_, width in (("q_out", QH * L.HEAD_DIM), ("k_out", KVH * L.HEAD_DIM),
                              ("v_out", KVH * L.HEAD_DIM)):
                tensors[n_] = torch.zeros(s, width, dtype=BF, device=DEV)
            cache_dtype = torch.uint8 if args.kv == 2 else BF
            tensors["kv_cache"] = torch.zeros(blocks, KVH, bs, 2 * L.HEAD_DIM, dtype=cache_dtype,
                                              device=DEV)
            slots = torch.randperm(blocks * bs, generator=g, device=DEV)[:s]
            if s > 2:
                slots[-1] = -1  # a padding token
            tensors["slot_mapping"] = slots.to(torch.int64)
            tensors["k_scale"] = torch.full((1,), 0.5, device=DEV)
            tensors["v_scale"] = torch.full((1,), 2.0, device=DEV)
            epoch[:1].add_(1)
            torch.cuda.synchronize()
            dist.barrier(group)
            t0 = time.time()
            K.run_layer(
                key, tensors, scratch=scratch, peers=peer.addresses, rank=rank,
                epoch=epoch, layer=0, front=args.front, rope=args.rope,
                kv=args.kv,
            )  # fmt: skip
            torch.cuda.synchronize()
            if args.nostop:
                words = epoch[: guard.GUARD_WORDS].tolist()
                print(f"rank {rank} s={s} step={step} guard words {words}", flush=True)
                ep = int(epoch[0])
                play, half = K.peer_layout(TP), K._half_bytes(TP)
                for region in K.PEER_REGIONS:
                    off = play[region][0] + (ep % 2) * half
                    n = TP * s * H // 2
                    tags = peer.bytes[off : off + 8 * n].view(torch.int32).view(TP, s, H // 2, 2)[..., 1]
                    bad = (tags != ep * 256 + 1).sum(dim=(1, 2)).tolist()
                    if any(bad):
                        print(f"rank {rank} {region}: stale pairs by src {bad}", flush=True)
            if step == 0:
                log(f"s={s} first launch (incl. compile) {time.time() - t0:.1f}s")
            ref = reference(w, x)

            def view(name, dtype, shape, pairs=False):
                off, n = lay[name]
                v = scratch[off : off + n]
                if pairs:
                    v = v.view(torch.int32).view(-1, 2)[:, 0].contiguous()
                return v.view(dtype)[: torch.Size(shape).numel()].view(shape)

            got = {
                "res1": view("res1", F32, (s, H)),
                "xbuf": view("xbuf", BF, (s, H)),
                "xqs": view("xqs", torch.uint8, (s, H // 32)),
            }
            msgs = [
                f"res1 {cos(got['res1'], ref['res1']):.6f}",
                f"x {cos(got['xbuf'], ref['xbuf']):.6f}",
                f"xqs== {float((got['xqs'] == ref['xqs']).float().mean()):.4f}",
            ]
            ok = cos(got["xbuf"], ref["xbuf"]) > 0.9999
            if args.upto != "x":
                rlog = view("rlog", F32, (s, E), pairs=True)
                hs = view("hs", BF, (s, SI))
                msgs += [f"rlog {cos(rlog, ref['rlog']):.6f}", f"hs {cos(hs, ref['hs']):.6f}"]
                ok &= cos(rlog, ref["rlog"]) > 0.9999 and cos(hs, ref["hs"]) > 0.999
            if args.upto == "experts":
                # sentinel words [src][token][H / 2], still unread (no FFN boundary)
                ep = int(epoch[0])
                off = K.peer_layout(TP)["ar3"][0] + (ep % 2) * K._half_bytes(TP)
                n = TP * s * H // 2
                ar3 = peer.bytes[off : off + 4 * n].view(torch.int32).view(TP, s, H // 2)
                mine = ar3[rank].contiguous().view(BF).view(s, H)
                if s > 4:  # two-shot: slot [rank] holds my partial of my columns only
                    cols = slice(rank * (H // TP), (rank + 1) * (H // TP))
                    mine, ref["routed_part"] = mine[:, cols], ref["routed_part"][:, cols]
                c_r = cos(mine, ref["routed_part"])
                msgs.append(f"routed {c_r:.6f}")
                ok &= c_r > 0.999
            if args.upto == "all":
                c_out = cos(tensors["out"], ref["out"])
                c_res = cos(tensors["res_out"], ref["res_out"])
                msgs += [f"res_out {c_res:.6f}", f"out {c_out:.6f}"]
                ok &= c_res > 0.9999 and c_out > 0.999
                if args.front:
                    fq, fk, fv = front_reference(
                        w, tensors["out"], tensors["positions"], args.rope
                    )
                    cq, ck, cv = (cos(tensors[n_], r_) for n_, r_ in
                                  (("q_out", fq), ("k_out", fk), ("v_out", fv)))
                    msgs += [f"q {cq:.6f} k {ck:.6f} v {cv:.6f}"]
                    ok &= min(cq, ck, cv) > 0.9999
                if args.front and args.kv:
                    # [blocks, KVH, bs, 2*D] -> [blocks*bs, KVH, 2*D]
                    cache = tensors["kv_cache"].transpose(1, 2).contiguous().view(-1, KVH, 2 * L.HEAD_DIM)
                    live = tensors["slot_mapping"] >= 0
                    got_kv = cache[tensors["slot_mapping"][live]]
                    kk = tensors["k_out"][live].view(-1, KVH, L.HEAD_DIM)
                    vv = tensors["v_out"][live].view(-1, KVH, L.HEAD_DIM)
                    if args.kv == 2:
                        f8 = torch.float8_e4m3fn
                        want = torch.cat([(kk.float() / 0.5).to(f8).view(torch.uint8),
                                          (vv.float() / 2.0).to(f8).view(torch.uint8)], -1)
                    else:
                        want = torch.cat([kk, vv], -1)
                    same = float((got_kv == want).float().mean())
                    untouched = int(cache.view(torch.uint8).float().abs().sum()) - int(
                        got_kv.view(torch.uint8).float().abs().sum())
                    msgs += [f"kv== {same:.4f} other {untouched}"]
                    ok &= same > 0.999 and untouched == 0
            ok_all &= ok
            log(f"s={s} step={step} " + " ".join(msgs) + (" ok" if ok else " FAIL"))
        if args.bench:
            # a CUDA graph of `bench` launches (as served), replayed
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(args.bench):
                    epoch[:1].add_(1)
                    K.run_layer(
                        key, tensors, scratch=scratch, peers=peer.addresses,
                        rank=rank, epoch=epoch, layer=i % 64, front=args.front,
                        rope=args.rope, kv=args.kv,
                    )  # fmt: skip
            for _ in range(2):
                torch.cuda.synchronize()
                dist.barrier(group)
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                ev[0].record()
                graph.replay()
                ev[1].record()
                torch.cuda.synchronize()
            us = ev[0].elapsed_time(ev[1]) * 1000 / args.bench
            log(f"s={s} {us:.1f} us a launch (graph)")
            if args.timeline:
                off, n = lay["tl"]
                tl = scratch[off : off + n].view(torch.int64).view(K.BLOCKS, -1).cpu()
                t0 = tl[:, 0].min()
                meds = []
                for p in (4, 9, 12, 13, 15, 18, 16, 20, 21):
                    v = tl[:, p]
                    v = v[v > 0]
                    meds.append(f"{p}:{float((v - t0).float().median()) / 100:.1f}")
                print(f"  rank {rank} medians " + " ".join(meds), flush=True)
                for p in range(24):
                    v = tl[:, p]
                    v = v[v > 0]
                    if v.numel():
                        d = (v - t0).float() / 100.0
                        log(f"  point {p:2d}: CTAs {v.numel():3d} min {d.min():8.1f} "
                            f"median {d.median():8.1f} max {d.max():8.1f} us")
    ok_all = all_ok(ok_all)
    log("PASS" if ok_all else "FAIL")
    peer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
