# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The sparse attention at 6-48 rows on one GPU (TP4's 16 local heads), from wq_b's BF16
output to wo_a's input, every layer its own weights and KV cache:

  q_norm + MXFP8 -> wq_b (low-latency) -> [the span] -> fused inverse RoPE + wo_a + MXFP8

Arms (the span):
  swapab      the chain's swap-AB (PDL, RoPE in the kernel, KV before the wait) + combine
  flashmla    SGLang's query RoPE into the zeroed 64-head pad, then FlashMLA as SGLang's
              backend calls it (split-KV schedule built ahead, slot sched_ahead)
  sgl_swapab  SGLang's query RoPE into the pad, then SGLang's own swap-AB (its backend's
              choice up to 40 rows)
  core        slot attn_verify_core's one-launch kernel (sm103/attention/verify_core.py), the
              window and the compressed keys gathered before the wait (core_index: the
              compressed keys after it, an index or compressor layer's order)
  vllm        vLLM's sparse_mla_cute (--vllm-root), on its own pool format (uniform E4M3
              KV, E4M3 query and probabilities): a reference, not a drop-in

``--kind reuse``: 128 window + 512 compressed columns; ``--kind window``: 128 columns.

- ``--isolated``: the span alone, flashinfer's bench_gpu_time_with_cupti under a CUDA
  graph with a cold L2 (first kernel start to last kernel end).
- otherwise the chain of ``--layers`` layers in one graph, from CUPTI kernel records
  (torch profiler): ``span`` = the attention's last end minus wq_b's end, ``layer`` = the
  time from one layer's q_norm start to the next one's; medians over layers and replays.

  python benchmark/bench_deepseek_v41_attn_wide.py --rows 24,48 --arms swapab,flashmla
"""

import argparse
import importlib
import json
import os
import statistics
import sys
import tempfile
import types

import torch
from bench_deepseek_v41_attn_half import EPS, PAGE, Q_LORA, SWA, TOPK, Layer

from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
from sgl_nvidia_mega.deepseek_v41.sm103.attention import swapab, verify_core, wo_a
from sgl_nvidia_mega.deepseek_v41.sm103.attention.q_norm_quant import rmsnorm_mxfp8

HEADS, PAD = 16, 64
ARMS = ("core", "swapab", "flashmla", "sgl_swapab", "vllm")


def vllm_kernel(root):
    """vLLM's kernel module without running the vllm packages' __init__ files."""
    name = "vllm.models.deepseek_v41.nvidia.specialized_decode.attention"
    prim = "vllm.models.common.ops.moe_tail_fusion"
    for full in (name, prim):
        parts = full.split(".")
        for i in range(1, len(parts) + 1):
            pkg = ".".join(parts[:i])
            if pkg not in sys.modules:
                mod = types.ModuleType(pkg)
                mod.__path__ = [os.path.join(root, *parts[:i])]
                sys.modules[pkg] = mod
    return importlib.import_module(name + ".sparse_mla_cute")


class Bench:
    def __init__(self, rows, ctx, layers, kind, arms, vllm_root):
        torch.manual_seed(0)
        self.rows, self.window = rows, kind == "window"
        maxpos = ctx + 64
        angles = torch.rand(maxpos, 32, device="cuda") * 6.3
        self.cis = torch.polar(torch.ones_like(angles), angles)
        self.freqs = torch.view_as_real(self.cis).flatten(-2).contiguous()
        self.cos_sin = torch.cat((self.cis.real, self.cis.imag), 1).contiguous()
        self.pos = torch.randint(ctx - 16, ctx, (rows,), device="cuda")
        self.lora = torch.randn(rows, Q_LORA, device="cuda").bfloat16()
        self.layers = [Layer(HEADS, rows, ctx, self.pos) for _ in range(layers)]
        self.lengths = torch.full((rows,), SWA, device="cuda", dtype=torch.int32)
        self.el = torch.full((rows,), TOPK, device="cuda", dtype=torch.int32)
        self.q_fixed = torch.randn(rows, HEADS, 512, device="cuda").bfloat16()
        mxfp8_ll.precompile(self.layers[0].wq_b[0], [rows], None)
        wo_a.precompile(rows, groups=2)
        verify_core.precompile()
        self.pad = torch.zeros(rows, PAD, 512, device="cuda", dtype=torch.bfloat16)
        self.sched = self._schedule() if "flashmla" in arms else None
        if "vllm" in arms:
            self.vllm = vllm_kernel(vllm_root)
            self.vllm.precompile(0, True)
            self.scale_inv = torch.ones(1, device="cuda")
            width = SWA if self.window else SWA + TOPK
            self.max_tokens = self.vllm._max_tokens(0, (width + 127) // 128)
            print(f"  vLLM _max_tokens at {width} columns: {self.max_tokens}")
            self.vllm._max_tokens = lambda *a: 64  # measured past its limit too
        for L in self.layers:
            L.sink64 = torch.zeros(PAD, device="cuda")
            L.sink64[:HEADS] = L.sink
            if "vllm" in arms:
                L.pool8 = L.swa.reshape(-1)[: L.swa.numel() // 584 * 512].view(-1, 512)
                L.pool8 = L.pool8.clone().view(torch.float8_e4m3fn)
                n = L.extra.shape[0] * PAGE
                L.extra8 = torch.randint(0, 120, (n, 512), dtype=torch.uint8).cuda()
                L.extra8 = L.extra8.view(torch.float8_e4m3fn)
                parts = [L.ids] if self.window else [L.ids, L.ei]
                L.table = torch.cat(parts, -1).squeeze(1).contiguous()
        self.lens = self.lengths + (0 if self.window else self.el)

    def _schedule(self):
        from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata
        from sglang.srt.layers.attention import deepseek_v4_backend as backend

        fm = get_mla_metadata()[0]
        L = self.layers[0]
        backend._maybe_precompute_flashmla_sched_meta(
            fm,
            q=self.pad.unsqueeze(1),
            indices=L.ids,
            topk_length=self.lengths,
            extra_indices=None if self.window else L.ei,
            extra_topk_length=None if self.window else self.el,
        )
        assert fm.tile_scheduler_metadata is not None
        return fm

    def span(self, arm, L, q):
        extra = (None,) * 3 if self.window else (L.extra, L.ei, self.el)
        if arm.startswith("swapab"):
            return swapab.swapab_attention(
                q.unsqueeze(1),
                L.swa,
                L.ids,
                self.lengths,
                L.sink,
                *extra,
                max_rows=64,
                pdl=True,
                narrow_combine=True,
                q_rope=(self.freqs, self.pos),
                kv_before_wait=True,
                combine_entry_trigger=True,
                **ARM_KWARGS.get(arm, {}),
            )
        if arm.startswith("core"):
            # as the step launches it: a window-only layer reads everything after the wait
            return verify_core.verify_core(
                q,
                self.freqs,
                self.pos,
                L.sink,
                verify_core.Caches(L.swa, L.ids, self.lengths, *extra),
                512**-0.5,
                **{
                    "early_window": not self.window,
                    "early_extra": not self.window,
                    **CORE_KWARGS.get(arm, {}),
                },
            )
        if arm == "vllm":
            out = torch.empty_like(q)
            self.vllm.sparse_mla_decode(
                q,
                L.pool8,
                L.extra8,
                L.table,
                self.lens,
                out,
                512**-0.5,
                1.0,
                L.sink,
                self.vllm.QRope(self.pos, self.cos_sin, self.scale_inv),
            )
            return out
        from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope

        fused_q_norm_rope(q, self.pad[:, :HEADS], None, self.cis, self.pos)
        if arm == "sgl_swapab":
            from sglang.kernels.ops.attention.dsv4 import decode_attention_sm100 as sgl

            sgl.MAX_ROWS = 64
            q_pad = self.pad.unsqueeze(1)[..., :HEADS, :]
            return sgl.swapab_attention(
                q_pad, L.swa, L.ids, self.lengths, L.sink64, *extra
            )
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_with_kvcache,
        )

        o = flash_mla_with_kvcache(
            q=self.pad.unsqueeze(1),
            k_cache=L.swa,
            head_dim_v=512,
            block_table=None,
            cache_seqlens=None,
            tile_scheduler_metadata=self.sched,
            softmax_scale=512**-0.5,
            is_fp8_kvcache=True,
            indices=L.ids,
            topk_length=self.lengths,
            attn_sink=L.sink64,
            extra_k_cache=extra[0],
            extra_indices_in_kvcache=extra[1],
            extra_topk_length=extra[2],
        )[0]
        return o.squeeze(1)[:, :HEADS]

    def run(self, arm):
        rows = self.rows
        for L in self.layers:
            _, q8, s8 = rmsnorm_mxfp8(
                self.lora, L.q_norm, EPS, pdl=True, row_tiles=rows > mxfp8_ll.MAX_ROWS
            )
            q = mxfp8_ll.linear(q8, s8, *L.wq_b, consumer=None)
            o = self.span(arm, L, q.view(rows, HEADS, 512))
            wo_a.fused_rope_wo_a(o.view(rows, 2, -1), L.wo_a, self.freqs, self.pos)

    def graph(self, arm):
        for _ in range(2):
            self.run(arm)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.run(arm)
        g.replay()
        torch.cuda.synchronize()
        return g

    def profile(self, g, replays):
        """Per layer: (span, layer period, [(kernel, start, end)]) in us."""
        from torch.profiler import ProfilerActivity
        from torch.profiler import profile as tprofile

        with tprofile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(replays):
                g.replay()
                torch.cuda.synchronize()
        path = tempfile.mktemp(suffix=".json")
        prof.export_chrome_trace(path)
        events = json.load(open(path))["traceEvents"]
        os.unlink(path)
        ks = [e for e in events if e.get("cat") in ("kernel", "gpu_memset")]
        ks.sort(key=lambda e: e["ts"])
        layers = []
        for e in ks:
            # CUPTI can drop the first record; a replay's layer 0 is not measured
            if "_rmsnorm_mxfp8" in e["name"] or not layers:
                layers.append([])
            layers[-1].append(
                (e["name"], e["ts"], e["ts"] + e["dur"], e.get("args", {}))
            )
        n = len(self.layers)
        spans, periods, middle = [], [], []
        for i, ks in enumerate(layers):
            if not 1 <= i % n < n - 1:
                continue
            end = max(k[2] for k in ks[2:-1])
            spans.append(end - ks[1][2])
            periods.append(layers[i + 1][0][1] - ks[0][1])
            middle.append(ks)
        return spans, periods, middle


ARM_KWARGS: dict[str, dict] = {}
CORE_KWARGS: dict[str, dict] = {
    "core_index": {"early_extra": False},
    "core_late": {"early_window": False, "early_extra": False},
    "core_t0": {"trigger": 0},
    "core_t2": {"trigger": 2},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default="6,12,18,24,30,36,42,48")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--kind", default="reuse,window")
    ap.add_argument("--ctx", type=int, default=100_000)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--kernels", action="store_true", help="per-kernel times")
    ap.add_argument("--vllm-root", default="/sgl-workspace/vllm")
    a = ap.parse_args()
    arms = a.arms.split(",")
    props = torch.cuda.get_device_properties(0)
    print(f"# {props.name} SMs={props.multi_processor_count} ctx={a.ctx}", flush=True)
    for kind in a.kind.split(","):
        for rows in map(int, a.rows.split(",")):
            b = Bench(
                rows, a.ctx, 1 if a.isolated else a.layers, kind, arms, a.vllm_root
            )
            for arm in arms:
                tag = f"{kind:6s} rows={rows:2d} {arm:12s}"
                if a.isolated:
                    from flashinfer.testing.utils import bench_gpu_time_with_cupti

                    us = [
                        t * 1e3
                        for t in bench_gpu_time_with_cupti(
                            lambda b=b, arm=arm: b.span(arm, b.layers[0], b.q_fixed),
                            dry_run_iters=10,
                            repeat_iters=100,
                            use_cuda_graph=True,
                        )
                    ]
                    s = statistics.median(us)
                    print(
                        f"{tag} isolated {s:6.2f} us [{min(us):.2f}-{max(us):.2f}]",
                        flush=True,
                    )
                    continue
                g = b.graph(arm)
                spans, periods, middle = b.profile(g, a.replays)
                q1, _, q3 = statistics.quantiles(spans, n=4)
                print(
                    f"{tag} span {statistics.median(spans):6.2f} us "
                    f"[{q1:.2f}-{q3:.2f}] layer {statistics.median(periods):6.2f} us",
                    flush=True,
                )
                if a.kernels:
                    for j in range(len(middle[0])):
                        col = [ks[j] for ks in middle]
                        rel = [
                            (ks[j][1] - ks[1][2], ks[j][2] - ks[1][2]) for ks in middle
                        ]
                        args = col[0][3]
                        print(
                            f"      {col[0][0][:58]:58s} "
                            f"{statistics.median(r[0] for r in rel):7.2f} -> "
                            f"{statistics.median(r[1] for r in rel):6.2f}  grid "
                            f"{args.get('grid')} smem {args.get('shared memory')} "
                            f"per SM {args.get('blocks per SM')}"
                        )
                del g
            del b
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
