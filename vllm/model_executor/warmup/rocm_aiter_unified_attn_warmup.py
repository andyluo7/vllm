# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile AITER unified attention's launch variants before serving.

AITER picks the split count, tile and warp count of its unified attention from
the batch (sequences, query tokens, longest query and key lengths), and each
pick is a separate Triton compile. The startup steps reach few of them: short
sequences, and decode graphs captured at one key length. Long-context traffic
reaches the rest while serving, each compile stalling every rank for about a
second. This runs each attention layer type over a grid of batches instead,
on a scratch cache laid out like the layer's (the kernels specialize on its
strides, and on whether it spans more than 2 GiB), with every block-table entry
on block 0 so that any key length fits.
"""

from __future__ import annotations

import itertools
import time
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# Scratch cache bytes: above 2 GiB, as a serving-size cache is.
_SCRATCH_BYTES = (2 << 30) + (64 << 20)
# The gfx950 kernel reads block-table entries past a sequence's last block.
# Serving only gets there with a sequence at max_model_len in the last row;
# the warmup batches do it on purpose, so its table has a spare row and spare
# columns (without them, 8 sequences of 1M keys fault the server).
_TABLE_PAD = 64
# Upper bound on query tokens x key length of one warmup launch beyond short
# keys; past it, prefill launches pick their variant by query length alone.
_MAX_WORK = 1 << 32


def _pow2_range(lo: int, hi: int) -> list[int]:
    values = []
    v = lo
    while v < hi:
        values.append(v)
        v *= 2
    return values + [hi]


def _seq_counts(max_num_seqs: int) -> list[int]:
    counts = set()
    n = 1
    while n <= max_num_seqs:
        counts.update((n, min(max_num_seqs, n * 3 // 2)))
        n *= 2
    return sorted(counts | {max_num_seqs})


def _batches(max_num_seqs, max_num_batched_tokens, max_model_len, decode_len):
    """(query lengths, key length) of the warmup batches: one sequence with a
    decode or prefill-chunk query, the rest decoding."""
    query_lens = sorted(
        {1, decode_len} | set(_pow2_range(16, max_num_batched_tokens))
    )
    key_lens = _pow2_range(16, max_model_len)
    for num_seqs in _seq_counts(max_num_seqs):
        for first in query_lens:
            if first + (num_seqs - 1) * decode_len > max_num_batched_tokens:
                continue
            for key_len in key_lens:
                if key_len < first or (key_len > 4096 and first * key_len > _MAX_WORK):
                    continue
                yield [first] + [decode_len] * (num_seqs - 1), key_len


@torch.inference_mode()
def _warm_layer(layer, batches, max_model_len, dtype, device) -> None:
    impl = layer.impl
    kv_cache = layer.kv_cache
    block_bytes = kv_cache.stride(0) * kv_cache.element_size()
    num_blocks = min(kv_cache.shape[0], cdiv(_SCRATCH_BYTES, block_bytes))
    scratch = torch.empty_strided(
        (num_blocks, *kv_cache.shape[1:]),
        kv_cache.stride(),
        dtype=kv_cache.dtype,
        device=device,
    ).zero_()
    key_cache, value_cache = impl.attention_kv_views(scratch)
    block_size = key_cache.shape[1]
    q_dtype = impl.fp8_dtype if layer.query_quant is not None else dtype
    max_seqs = max(len(q) for q, _ in batches)
    max_tokens = max(sum(q) for q, _ in batches)
    block_table = torch.zeros(
        max_seqs + 1,
        cdiv(max_model_len, block_size) + _TABLE_PAD,
        dtype=torch.int32,
        device=device,
    )
    query = torch.zeros(
        max_tokens, impl.num_heads, impl.head_size, dtype=dtype, device=device
    ).to(q_dtype)
    output = torch.empty(
        max_tokens, impl.num_heads, impl.head_size, dtype=dtype, device=device
    )
    if impl._long_prefill_flash_attention(query, key_cache):
        # Load the flash attention module that long prefill chunks take.
        cu_seqlens = torch.tensor([0, 128], dtype=torch.int32, device=device)
        k_warm = key_cache[: cdiv(128, block_size)].flatten(0, 1)[:128]
        v_warm = value_cache[: cdiv(128, block_size)].flatten(0, 1)[:128]
        if query.dtype == impl.fp8_dtype:
            from aiter import flash_attn_varlen_fp8_pertensor_func

            flash_attn_varlen_fp8_pertensor_func(
                query[:128],
                k_warm,
                v_warm,
                layer._q_scale.reshape(1),
                layer._k_scale.reshape(1),
                layer._v_scale.reshape(1),
                cu_seqlens,
                cu_seqlens,
                128,
                128,
                causal=True,
                softmax_scale=impl.scale,
            )
        else:
            from aiter import flash_attn_varlen_func

            flash_attn_varlen_func(
                query[:128],
                k_warm.to(query.dtype),
                v_warm.to(query.dtype),
                cu_seqlens,
                cu_seqlens,
                128,
                128,
                causal=True,
                softmax_scale=impl.scale,
            )
    for query_lens, key_len in batches:
        num_seqs = len(query_lens)
        num_tokens = sum(query_lens)
        cu_seqlens_q = torch.tensor(
            [0, *itertools.accumulate(query_lens)], dtype=torch.int32, device=device
        )
        seqused_k = torch.full((num_seqs,), key_len, dtype=torch.int32, device=device)
        impl.causal_attention(
            layer,
            query[:num_tokens],
            key_cache,
            value_cache,
            output[:num_tokens],
            cu_seqlens_q,
            max(query_lens),
            seqused_k,
            key_len,
            block_table[:num_seqs],
        )


def rocm_aiter_unified_attn_warmup(worker: Worker) -> None:
    """Compile AITER unified attention for the batches serving can reach."""
    if not current_platform.is_rocm():
        return
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionImpl,
    )

    vllm_config = worker.vllm_config
    layers = {}
    for layer in vllm_config.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        if (
            not isinstance(impl, RocmAiterUnifiedAttentionImpl)
            or impl.attn_type != AttentionType.DECODER
            or impl.kv_sharing_target_layer_name is not None
            or layer.kv_cache.numel() == 0
        ):
            continue
        key = (
            impl.sliding_window,
            impl.num_heads,
            impl.num_kv_heads,
            impl.head_size,
            impl.kv_cache_dtype,
            layer.query_quant is not None,
            impl.sinks is not None,
            impl.alibi_slopes is not None,
            bool(impl.logits_soft_cap),
        )
        layers.setdefault(key, layer)
    if not layers:
        return

    scheduler_config = vllm_config.scheduler_config
    spec_config = vllm_config.speculative_config
    num_spec = spec_config.num_speculative_tokens if spec_config is not None else 0
    model_config = vllm_config.model_config
    batches = list(
        _batches(
            scheduler_config.max_num_seqs,
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            1 + num_spec,
        )
    )
    start = time.perf_counter()
    for layer in layers.values():
        _warm_layer(
            layer, batches, model_config.max_model_len, model_config.dtype, worker.device
        )
    torch.accelerator.synchronize()
    logger.info(
        "Warmed up AITER unified attention for %d layer types over %d batches "
        "in %.1f s.",
        len(layers),
        len(batches),
        time.perf_counter() - start,
    )
