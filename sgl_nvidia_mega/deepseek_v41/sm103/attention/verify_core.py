# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot attn_verify_core: the sparse attention of a verify step at attention TP4 (16 local
heads) in one launch, in place of swap-AB + combine or FlashMLA, on SGLang's V4 KV layout
(src/verify_core.cu, derived from vLLM's sparse_mla_cute.py; the origin and the changes are
listed there).

This module is the host side: the call's checks and the launch, one cluster of 5 CTAs per
row (128 window + 512 compressed keys, 128 per CTA), or one CTA per row on window-only
layers, two CTAs per SM. The kernel applies the query's RoPE; the output is before its
inverse RoPE, as swap-AB's (the fused wo_a applies it).

Numerics: not bitwise with swap-AB or FlashMLA. The keys and values keep their stored
precision and the query is BF16; P is BF16 without swap-AB's compensation term, and a P
that its key's scale takes below 2^-14 of the head's largest counts as 0.
Variants compile at build (:func:`precompile`), never under CUDA-graph capture.
"""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path
from typing import NamedTuple, Optional

import torch

from sgl_nvidia_mega.common.jit import Kernel, compile_source, launch, load, pointer

from .kv_layout import KVLayout

SOURCE = Path(__file__).resolve().parent / "src" / "verify_core.cu"
HEADS = 16
HEAD_DIM = 512
WINDOW = 128
TOP_K = 512
KEYS_PER_CTA = 128
SPARSE_CHUNKS = 5
THREADS = 128
# Smem in the kernel: two CTAs per SM
SHARED_BYTES = 115_712
ROW_BYTES = KVLayout.V4.bytes_per_token


class Caches(NamedTuple):
    """One layer's caches, as ``chain.resolve_caches`` returns them."""

    swa: torch.Tensor  # [pages, page, 1, 584]
    swa_indices: torch.Tensor  # [rows, 1, <= 128] int32
    swa_lengths: torch.Tensor  # [rows] int32
    extra: Optional[torch.Tensor]  # [pages, page, 1, 584]
    extra_indices: Optional[torch.Tensor]  # [rows, 1, <= 512] int32
    extra_lengths: Optional[torch.Tensor]  # [rows] int32


def _range_reason(name: str, pool, indices, lengths, width: int) -> str:
    page = pool.shape[1]
    if pool.shape[-1] != ROW_BYTES:
        return f"{name} rows of {pool.shape[-1]} B (the V4 layout's {ROW_BYTES})"
    if page <= 0 or page & (page - 1):
        return f"{name} page of {page} tokens (a power of two)"
    if pool.data_ptr() % 16 or pool.stride(0) * pool.element_size() % 16:
        return f"{name} pages not 16-byte aligned"
    if not 0 < indices.shape[-1] <= width:
        return f"{indices.shape[-1]} {name} indices (at most {width})"
    if indices.dtype != torch.int32 or indices.stride(-1) != 1:
        return f"{name} indices {indices.dtype} strides {indices.stride()}"
    if lengths.dtype != torch.int32 or not lengths.is_contiguous():
        return f"{name} lengths {lengths.dtype} strides {lengths.stride()}"
    return ""


def reason(heads: int, caches: Caches) -> str:
    """Why the kernel cannot take this call, or ""."""
    if heads != HEADS:
        return f"{heads} local heads (the kernel takes {HEADS})"
    why = _range_reason(
        "window", caches.swa, caches.swa_indices, caches.swa_lengths, WINDOW
    )
    if not why and caches.extra is not None:
        why = _range_reason(
            "compressed",
            caches.extra,
            caches.extra_indices,
            caches.extra_lengths,
            TOP_K,
        )
    return why


@cache
def load_kernel(device_index: int, chunks: int, pos_int64: bool) -> Kernel:
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)  # make the primary context current
        major, minor = torch.cuda.get_device_capability(device_index)
        cubin = compile_source(
            SOURCE.read_text(),
            f"verify_core_c{chunks}_p{int(pos_int64)}",
            f"sm_{major}{minor}a",
            (
                "-std=c++17",
                "-default-device",
                f"-DVC_CHUNKS={chunks}",
                f"-DVC_POS_INT64={int(pos_int64)}",
                f"-DVC_SMEM_BYTES={SHARED_BYTES}",
            ),
        )
        return load(cubin, "dsv41_verify_core", (THREADS, 1, 1), SHARED_BYTES)


def precompile(*, device_index: int | None = None) -> None:
    if device_index is None:
        device_index = torch.cuda.current_device()
    for chunks in (1, SPARSE_CHUNKS):
        for pos_int64 in (False, True):
            load_kernel(device_index, chunks, pos_int64)


def _range_args(pool, indices, lengths) -> list:
    if pool is None:
        pool_args = [ctypes.c_void_p(0), ctypes.c_int64(0), ctypes.c_int(0)]
        return [
            *pool_args,
            ctypes.c_int(0),
            ctypes.c_void_p(0),
            ctypes.c_int64(0),
            ctypes.c_int(0),
            ctypes.c_void_p(0),
        ]
    pages, page = pool.shape[:2]
    return [
        pointer(pool),
        ctypes.c_int64(pool.stride(0) * pool.element_size()),
        ctypes.c_int(page.bit_length() - 1),
        ctypes.c_int(pages * page),
        pointer(indices),
        ctypes.c_int64(indices.stride(0)),
        ctypes.c_int(indices.shape[-1]),
        pointer(lengths),
    ]


def verify_core(
    q: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    caches: Caches,
    softmax_scale: float,
    *,
    early_window: bool = False,
    early_extra: bool = False,
    trigger: int = 1,
) -> torch.Tensor:
    """[rows, 16, 512] bf16, before the inverse RoPE, for the unroped ``q`` [rows, 16, 512]
    bf16 (unit stride inside a row), ``freqs`` fp32 [S, 64] (cos, sin interleaved),
    ``positions`` [rows] int32/int64 and ``sink`` fp32 [>= 16]. ``early_window`` /
    ``early_extra``: that range's indices, lengths and KV rows are read before the PDL wait
    (the caller's guarantee: no kernel still in flight writes them). ``trigger``: when the
    dependents launch (0 at entry, 1 after the wait, 2 once the scores are issued)."""
    rows = q.shape[0]
    q2 = q.reshape(rows, -1)
    why = reason(q.shape[-2], caches)
    if why:
        raise ValueError(f"verify_core: {why}")
    if not (
        q.dtype == torch.bfloat16
        and q2.shape[1] == HEADS * HEAD_DIM
        and q2.stride(1) == 1
        and q2.stride(0) % 8 == 0
        and q2.data_ptr() % 16 == 0
    ):
        raise ValueError(
            f"verify_core: q {q.dtype} {tuple(q.shape)} strides {q.stride()}"
        )
    if not (
        freqs.dtype == torch.float32
        and freqs.dim() == 2
        and freqs.shape[1] == 64
        and freqs.is_contiguous()
        and freqs.data_ptr() % 16 == 0
    ):
        raise ValueError("verify_core: freqs must be a contiguous fp32 [S, 64]")
    if not (
        positions.dtype in (torch.int32, torch.int64)
        and positions.shape == (rows,)
        and positions.is_contiguous()
    ):
        raise ValueError(
            "verify_core: positions must be a contiguous int32/int64 [rows]"
        )
    if sink.dtype != torch.float32 or sink.stride(0) != 1 or sink.numel() < HEADS:
        raise ValueError("verify_core: sink must be fp32 with >= 16 unit-stride values")
    chunks = 1 if caches.extra is None else SPARSE_CHUNKS
    out = torch.empty(rows, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    launch(
        load_kernel(q.device.index, chunks, positions.dtype == torch.int64),
        (chunks, rows, 1),
        [
            pointer(q2),
            ctypes.c_int64(q2.stride(0)),
            pointer(freqs),
            pointer(positions),
            *_range_args(caches.swa, caches.swa_indices, caches.swa_lengths),
            *_range_args(caches.extra, caches.extra_indices, caches.extra_lengths),
            pointer(sink),
            pointer(out),
            ctypes.c_float(softmax_scale),
            ctypes.c_int(int(early_window) | int(early_extra) << 1),
            ctypes.c_int(trigger),
        ],
        torch.cuda.current_stream(q.device).cuda_stream,
        cluster=(chunks, 1, 1) if chunks > 1 else None,
    )
    return out
