# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot hop_a_wide on one GPU: wo_b's publishing GEMM at 9-48 rows against the
FlashInfer GEMM SGLang's wo_b runs.

  --gemm    output and mailbox parity per row count, for every --cta-n / tactic
  --sweep   microseconds per launch (CUPTI, CUDA graph, cold L2, --layers weights) of
            the stock GEMM (untuned, then autotuned as SGLang does) and of the
            publishing kernel's
  --router  SGLang's two router GEMMs at the same rows (slot gate_router_wide): time of
            each alone, and of a wo_b -> router chain; error against FP64

``multimem.st`` is undefined on an ordinary address, so on one GPU the 16-byte
multicast store is replaced, before any kernel compiles, by one ordinary store per
rank. The hop itself is in bench_deepseek_v41_hop_a_wide_tp.py.
"""

import argparse
import math
import statistics
from types import SimpleNamespace

import torch

HIDDEN, HC, K = 5120, 4, 2048


def local_store(tp: int, stride: int):
    """``stmc_bf16x8`` as ``tp`` ordinary 16-byte stores ``stride`` bytes apart."""
    from cutlass import Int64
    from cutlass.cutlass_dsl import dsl_user_op

    from sgl_nvidia_mega.common.sync import _asm

    @dsl_user_op
    def store(address: Int64, values, *, loc=None, ip=None) -> None:
        words = [values[i].ir_value(loc=loc, ip=ip) for i in range(4)]
        for r in range(tp):
            target = address + r * stride
            _asm(
                None,
                [target.ir_value(loc=loc, ip=ip), *words],
                "st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};",
                "l,r,r,r,r",
                side_effects=True,
                loc=loc,
                ip=ip,
            )

    return store


class LocalTarget:
    """The part of ``AllReduceMHC`` the publisher reads, on an ordinary mailbox."""

    def __init__(self, *, tp: int, rank: int, capacity: int, device):
        self.tp, self.rank, self.capacity = tp, rank, capacity
        self.hidden_size = HIDDEN
        self.mailbox = torch.empty(
            (3, tp, capacity, HIDDEN), dtype=torch.bfloat16, device=device
        )
        self.stage = torch.zeros(2, dtype=torch.int32, device=device)

    def publish_target(self):
        return self.mailbox.data_ptr(), self.stage.data_ptr()

    def mark_published(self, x):
        pass


def make_linear(gen, n=HIDDEN, k=K):
    from flashinfer import mxfp8_quantize

    w = torch.randn(n, k, device="cuda", generator=gen) / math.sqrt(k)
    q, sf = mxfp8_quantize(w.bfloat16(), is_sf_swizzled_layout=True)
    return SimpleNamespace(
        weight=q.contiguous(),
        weight_scale_inv_swizzled=sf.reshape(-1).contiguous(),
        bias=None,
    )


def activation(rows, gen, zero_row=True):
    """BF16 rows of mixed magnitude, their plain 128x4 MXFP8 pair and, per 8-row tile,
    the row-tile pair."""
    from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll

    x = torch.randn(rows, K, device="cuda", generator=gen)
    x *= torch.exp2(torch.randint(-6, 7, (rows, K // 32), device="cuda", generator=gen))\
        .repeat_interleave(32, 1)  # fmt: skip
    x = x.bfloat16()
    if zero_row:
        x[-1] = 0
    q, sf = mxfp8_ll.quantize(x)
    tiles = [mxfp8_ll.quantize(x[t : t + 8].contiguous()) for t in range(0, rows, 8)]
    row_tile = mxfp8_ll.RowTileMxfp8(
        torch.cat([t for t, _ in tiles]),
        torch.cat([s.reshape(-1)[: K // 128 * 512] for _, s in tiles]),
    )
    return x, (q, sf.reshape(-1)), row_tile


def stock(linear, qa, out=None):
    from flashinfer import mm_mxfp8

    return mm_mxfp8(
        qa[0],
        linear.weight.t(),
        qa[1],
        linear.weight_scale_inv_swizzled,
        out_dtype=torch.bfloat16,
        out=out,
        backend="cute-dsl",
    )


def smem_bytes(cta_n, cta_k, stages, split):
    sf = cta_k // 32
    stage = (128 + cta_n) * cta_k + (128 + cta_n + 128) * sf
    return stage * stages + (split - 1) * 128 * (cta_n // split) * 4 + 1024


def wide_tactics(cta_n):
    from cutlass.utils import get_smem_capacity_in_bytes

    cap = get_smem_capacity_in_bytes("sm_100")
    for cta_k in (128, 256):
        for split in (1, 2, 4):
            if (cta_n // split) % 8:
                continue
            fit = [
                s
                for s in range(2, 13)
                if smem_bytes(cta_n, cta_k, s, split) <= cap
                and s <= K // cta_k // split
            ]
            for s in sorted({fit[-1], fit[len(fit) // 2]}) if fit else ():
                yield (cta_k, s, 1, split)


def ulp_error(a, b, magnitude):
    """Largest |a - b| in units of BF16 epsilon times the row dot product's magnitude."""
    return ((a.float() - b.float()).abs() / (magnitude * 2.0**-8)).max().item()


def check_mailbox(target, rows, c, generation):
    """The published slot equals C with -0 cleared; nothing else in the mailbox moved."""
    expect = torch.full_like(target.mailbox, 7.0)
    clean = torch.where(c == 0, torch.zeros_like(c), c)
    expect[generation, target.rank, :rows] = clean
    same = torch.equal(target.mailbox.view(torch.int16), expect.view(torch.int16))
    return same and target.stage.tolist() == [generation, generation]


def run_gemm(args):
    from sgl_nvidia_mega.deepseek_v41.sm103 import wo_b_publish

    wo_b_publish.stmc_bf16x8 = local_store(1, 0)
    gen = torch.Generator(device="cuda").manual_seed(3)
    linear = make_linear(gen)
    w = linear_float(linear)
    failures = 0
    for cta_n in args.cta_n:
        target = LocalTarget(tp=4, rank=2, capacity=48, device="cuda")
        pub = wo_b_publish.PublishingMxfp8Linear(target)
        for tactic in args.tactic or list(wide_tactics(cta_n)):
            worst, mail, exact = 0.0, True, True
            for rows in args.rows:
                if rows > cta_n:
                    continue
                for trial in range(args.trials):
                    x, qa, _ = activation(rows, gen)
                    ref = stock(linear, qa)
                    generation = trial % 3
                    target.mailbox.fill_(7.0)
                    target.stage.fill_(generation)
                    c = pub(linear, (*qa, qa[0].shape), tactic=tactic, cta_n=cta_n)
                    torch.cuda.synchronize()
                    mail &= check_mailbox(target, rows, c, generation)
                    exact &= torch.equal(c.view(torch.int16), ref.view(torch.int16))
                    mag = x.float().abs() @ w.abs().t() + 1e-30
                    worst = max(worst, ulp_error(c, ref, mag))
            ok = mail and (exact or (tactic[3] > 1 and worst < 1.0))
            failures += not ok
            print(
                f"gemm cta_n={cta_n} tactic={tactic} bitwise={exact} "
                f"max_err/(eps*|x||w|)={worst:.3g} mailbox={mail} {'ok' if ok else 'FAIL'}",
                flush=True,
            )
    failures += check_wo_a_input(linear, gen, args)
    print(f"gemm failures: {failures}")
    return failures


def check_wo_a_input(linear, gen, args):
    """The serving path's operand: fused wo_a's MXFP8 pair through ``precompile`` and
    ``prepare``, at the tile and tactic the row count selects."""
    from sgl_nvidia_mega.deepseek_v41.sm103 import wo_b_publish
    from sgl_nvidia_mega.deepseek_v41.sm103.attention import wo_a

    wo_a.precompile(max(args.rows), skip_rope=True)
    w_a = (torch.randn(2, 1024, 4096, device="cuda", generator=gen) / 64).bfloat16()
    target = LocalTarget(tp=4, rank=3, capacity=48, device="cuda")
    pub = wo_b_publish.PublishingMxfp8Linear(target)
    failures = 0
    for rows in args.rows:
        o = torch.randn(rows, 2, 4096, device="cuda", generator=gen).bfloat16()
        q = wo_a.fused_rope_wo_a(o, w_a, skip_rope=True)
        pub.precompile(linear, rows)
        prepared = pub.prepare(linear, q)
        if prepared is None:
            print(f"wo_a -> wo_b rows={rows}: declined FAIL", flush=True)
            failures += 1
            continue
        target.mailbox.fill_(7.0)
        target.stage.fill_(1)
        c, ref = pub(linear, prepared), stock(linear, q)
        mail = check_mailbox(target, rows, c, 1)
        exact = torch.equal(c.view(torch.int16), ref.view(torch.int16))
        ok = mail and (exact or pub._tactics[rows][3] > 1)
        failures += not ok
        print(f"wo_a -> wo_b rows={rows} cta_n={wo_b_publish.cta_rows(rows)} "
              f"tactic={pub._tactics[rows]} bitwise={exact} mailbox={mail} "
              f"{'ok' if ok else 'FAIL'}", flush=True)  # fmt: skip
    return failures


def linear_float(linear):
    """The MXFP8 weight's values, [N, K] FP32 (128x4 swizzled scales)."""
    n, k = linear.weight.shape
    r = torch.arange(n, device="cuda")[:, None]
    g = torch.arange(k // 32, device="cuda")[None]
    offset = (
        (r // 128) * (k // 128) * 512
        + (g // 4) * 512
        + ((r % 32) * 4 + (r // 32) % 4) * 4
        + g % 4
    )
    sf = linear.weight_scale_inv_swizzled.view(torch.uint8)[offset].float()
    return linear.weight.float() * torch.exp2(sf - 127).repeat_interleave(32, 1)


def cupti_us(fn, launches, iters):
    from flashinfer.testing.utils import bench_gpu_time_with_cupti

    fn()  # loads every kernel: a first launch inside the capture can invalidate it
    torch.cuda.synchronize()
    times = bench_gpu_time_with_cupti(
        fn, dry_run_iters=5, repeat_iters=iters, use_cuda_graph=True, cold_l2_cache=True
    )
    return statistics.median(times) * 1e3 / launches  # the helper returns ms


def run_sweep(args):
    import flashinfer

    from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll, wo_b_publish

    wo_b_publish.stmc_bf16x8 = local_store(1, 0)
    gen = torch.Generator(device="cuda").manual_seed(5)
    layers = [make_linear(gen) for _ in range(args.layers)]
    target = LocalTarget(tp=4, rank=1, capacity=48, device="cuda")
    pub = wo_b_publish.PublishingMxfp8Linear(target)
    for rows in args.rows:
        _, qa, row_tile = activation(rows, gen)
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")

        def run_stock(qa=qa, out=out):
            for w in layers:
                stock(w, qa, out)

        untuned = cupti_us(run_stock, args.layers, args.iters)
        with torch.inference_mode(False), torch.no_grad(), flashinfer.autotune(True):
            stock(layers[0], qa, out)
        tuned = cupti_us(run_stock, args.layers, args.iters)
        print(f"stock rows={rows} untuned={untuned:.2f} tuned={tuned:.2f}", flush=True)
        found = []
        for cta_n in args.cta_n:
            if cta_n == 8:
                tactics, x = mxfp8_ll.offered_tactics(HIDDEN, K, 8), row_tile
                tactics = [
                    t for t in tactics if t[:2] in ((256, 4), (128, 8), (128, 6))
                ]
            else:
                tactics, x = list(wide_tactics(cta_n)), qa
                if rows > cta_n:
                    continue
            for tactic in args.tactic or tactics:
                prepared = (x[0], x[1], x[0].shape)
                pub._compile(tactic, torch.bfloat16, prepared[0].device, cta_n)

                def run_pub(prepared=prepared, tactic=tactic, cta_n=cta_n):
                    for w in layers:
                        pub(w, prepared, tactic=tactic, cta_n=cta_n)

                us = cupti_us(run_pub, args.layers, args.iters)
                found.append((us, cta_n, tactic))
        found.sort()
        for cta_n in args.cta_n:
            best = [f for f in found if f[1] == cta_n][:4]
            if best:
                print(f"publish rows={rows} cta_n={cta_n} "
                      + " ".join(f"{t}:{u:.2f}" for u, _, t in best), flush=True)  # fmt: skip


def run_router(args):
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    gen = torch.Generator(device="cuda").manual_seed(9)
    routers = [
        (torch.randn(384, HIDDEN, device="cuda", generator=gen) / 71).bfloat16()
        for _ in range(args.layers)
    ]
    linears = [make_linear(gen) for _ in range(args.layers)]
    kernels = {
        "cublas": linear_bf16_fp32,
        "tiny": lambda x, w: tiny_gemm_bf16(x, w, out_dtype=torch.float32),
    }
    failures = 0
    for rows in args.rows:
        x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).bfloat16()
        _, qa, _ = activation(rows, gen)
        want = x.double() @ routers[0].double().t()
        size = x.double().abs() @ routers[0].double().abs().t()
        line = []
        for name, gemm in kernels.items():
            got = gemm(x, routers[0])
            error = ((got.double() - want).abs() / size).max().item()
            # K FP32 additions: far below K * 2^-24 = 3e-4
            failures += not error < 1e-5

            def alone(gemm=gemm, x=x):
                for w in routers:
                    gemm(x, w)

            def chain(gemm=gemm, qa=qa):
                for linear, w in zip(linears, routers):
                    gemm(stock(linear, qa), w)

            line.append(
                f"{name} {cupti_us(alone, args.layers, args.iters):.2f} us, after wo_b "
                f"{cupti_us(chain, args.layers, args.iters):.2f} us/pair, "
                f"error/(|x||w|) {error:.2g}"
            )
        print(f"router rows={rows}: " + "; ".join(line), flush=True)
    return failures


def main():
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gemm", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--router", action="store_true")
    p.add_argument("--rows", type=ints, default=[18, 24, 30, 36, 42, 48])
    p.add_argument("--cta-n", type=ints, default=[24, 32, 48])
    p.add_argument("--tactic", type=lambda s: [tuple(ints(t)) for t in s.split("/")])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=15)
    args = p.parse_args()
    print(f"# {torch.cuda.get_device_name()} {args}", flush=True)
    failures = 0
    with torch.inference_mode():
        if args.gemm:
            failures += run_gemm(args)
        if args.sweep:
            run_sweep(args)
        if args.router:
            failures += run_router(args)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
