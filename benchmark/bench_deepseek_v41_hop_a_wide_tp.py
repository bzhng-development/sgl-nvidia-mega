# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hop A at 6-48 rows (slot hop_a_wide) on its serving Runner: parity under replay, and time.

A CUDA graph holds ``--layers`` pairs of hops as a step issues them: wo_b publishing into
hop A, then hop B's MoE finalize on the same mailbox. Graphs of several row counts take
turns, so the small (6, 12 rows) and the wide (18-48) mailbox both cycle their three
generations. Before every replay each rank draws new activations, routed rows, residuals
and mixes, so a slot left over from any earlier hop holds other values and moves the sum;
each rank also sleeps a random time before the replay, and in half of the graphs a
different rank sleeps before each layer. The reference is SGLang's own kernels on the
same tensors: all_reduce_mhc_post_combine_norm for hop A and
moe_finalize_all_reduce_mhc_post_combine_norm for hop B. The hops may differ from them
by one BF16 rounding of a few values in 10^5; a stale 16-byte fragment differs by the
size of the row. The normalized rows are checked against torch on the hop's own streams.
A last step plants a stale fragment and must see it reported.

  torchrun --nproc_per_node 4 benchmark/bench_deepseek_v41_hop_a_wide_tp.py --parity --timing
  python benchmark/bench_deepseek_v41_hop_a_wide_tp.py --emulate   # one GPU, four ranks

``--emulate`` runs hop A for four ranks on one GPU, each with its own mailbox, against
torch. ``multimem.st`` is undefined on ordinary memory, so there each multicast becomes
four ordinary stores, and every rank publishes before any collects. It covers the
indexing, the scales and the generations, not the race between ranks.

``--timing`` reads kernel start and end times from CUPTI (torch.profiler) over graph
replays of a 40-layer chain: fused wo_a, wo_b, all-reduce + mHC, MoE router.
"""

import argparse
import math
import os
import random
import statistics
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from bench_deepseek_v41_hop_a_wide import HC, HIDDEN, K, local_store, make_linear, stock

TOP_K, EPS, TP = 6, 1e-6, 4
SMALL, WIDE = 16, 48
SLEEP_PER_US = 2000  # torch.cuda._sleep cycles, about 1 us


class Rank:
    """One rank: its Runner, its weights and the tensors its graphs read."""

    def __init__(self, rank, runner, stream, layers, rows, seed):
        self.rank, self.runner, self.stream = rank, runner, stream
        self.local = torch.Generator("cuda").manual_seed(seed * 1000 + rank)
        self.common = torch.Generator("cuda").manual_seed(seed)
        self.linears = [make_linear(self.local) for _ in range(layers)]
        taken = runner.precompile_publish(self.linears[0], sorted(rows))
        if taken != sorted(rows):
            raise RuntimeError(f"hop A compiled for {taken}, not {sorted(rows)}")
        self.inputs = {r: [self._alloc(r) for _ in range(layers)] for r in rows}
        torch.cuda.synchronize()

    def _alloc(self, rows):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device="cuda")

        gemm2 = rows * TOP_K + 8
        idx = torch.randperm(gemm2, device="cuda", generator=self.common)[
            : rows * TOP_K
        ]
        held = torch.rand(rows * TOP_K, device="cuda", generator=self.local) >= 0.15
        return SimpleNamespace(
            rows=rows,
            codes=zeros(rows, K, dtype=torch.uint8),
            scales=zeros(-(-rows // 8) * K // 128 * 512, dtype=torch.uint8),
            residual=zeros(rows, HC, HIDDEN),
            post=zeros(rows, HC, dtype=torch.float32),
            comb=zeros(rows, HC, HC, dtype=torch.float32),
            pre=zeros(rows, HC, dtype=torch.float32),
            norm=zeros(HIDDEN),
            gemm2=zeros(gemm2, HIDDEN),
            weights=zeros(rows, TOP_K, dtype=torch.float32),
            shared=zeros(rows, HIDDEN),
            idx=torch.where(held, idx, -1).int(),
        )

    def load(self, rows):
        """New values in every input of the ``rows`` graphs, on this rank's stream."""
        for a in self.inputs[rows]:
            # random E4M3 codes without the NaN 0x7F, scales 2^-6 to 2^1
            a.codes.random_(0, 256, generator=self.local).bitwise_and_(0xEF)
            a.scales.random_(121, 129, generator=self.local)
            a.gemm2.normal_(0, 1, generator=self.local)
            a.shared.normal_(0, 1, generator=self.local)
            # replicated across the ranks, as in a TP group
            a.residual.normal_(0, 1, generator=self.common)
            a.weights.uniform_(generator=self.common)
            for t in (a.post, a.comb, a.pre):
                t.uniform_(-1, 1, generator=self.common)
            a.norm.uniform_(0.5, 1.5, generator=self.common)

    def quantized(self, a):
        """The pair wo_b takes: row-tile scales at 9-16 rows, else plain 128x4."""
        from sgl_nvidia_mega.deepseek_v41.sm103.mxfp8_ll import RowTileMxfp8

        codes = a.codes.view(torch.float8_e4m3fn)
        if 8 < a.rows <= SMALL:
            return RowTileMxfp8(codes, a.scales)
        return codes, a.scales

    def hops(self, rows, skew):
        """Per layer: (wo_b partial, hop A's outputs, hop B's outputs)."""
        out = []
        for index, (linear, a) in enumerate(zip(self.linears, self.inputs[rows])):
            if skew and index % TP == self.rank:
                torch.cuda._sleep(15 * SLEEP_PER_US)
            mix = (a.residual, a.post, a.comb, a.pre, a.norm, EPS)
            partial = self.runner.publish_wo_b(linear, self.quantized(a))
            if partial is None:
                raise RuntimeError(f"the publishing GEMM declined {rows} rows")
            hop_a = self.runner.hop_a(partial, *mix)
            self.runner.check_consumed()
            hop = self.runner.hop_for(rows)
            hop_b = hop.finalize(
                a.gemm2, a.weights, a.idx.view(rows, TOP_K), a.shared, *mix
            )
            out.append((partial, hop_a, hop_b))
        return out

    def capture(self, fn):
        """``fn``'s launches as a CUDA graph on this rank's stream, and its result."""
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            result = fn()
        return graph, result


class Tally:
    """Differences from the reference, summed on the GPU without a host sync."""

    def __init__(self):
        self.values = 0
        self.unequal = torch.zeros((), dtype=torch.int64, device="cuda")
        self.wrong = torch.zeros((), dtype=torch.int64, device="cuda")

    def add(self, got, want):
        for g, w in zip(got, want):
            gf, wf = g.float(), w.float()
            error = (gf - wf).abs()
            size = wf.abs().amax(-1, keepdim=True)
            self.values += g.numel()
            self.unequal += (error != 0).sum()
            # non-finite values are wrong too: the comparison is false for NaN
            self.wrong += (~(error <= size * 2.0**-6)).sum()

    def read(self):
        return int(self.unequal), int(self.wrong)


def new_runner(rank, group, deadline_s):
    from sgl_nvidia_mega.deepseek_v41.sm103.runner import Runner

    runner = Runner(device=torch.device("cuda", torch.cuda.current_device()), rank=rank)
    runner.build_hop(
        group=group,
        hidden=HIDDEN,
        hc_mult=HC,
        top_k=TOP_K,
        capacity=SMALL,
        wide_capacity=WIDE,
        deadline_s=deadline_s,
        hop_b=True,
        early_trigger=True,
        hop_b_start_trigger=True,
        mbarrier_exchange=True,
    )
    return runner


# ------------------------------------------------------------- one GPU, four ranks


def emulated_runners(deadline_s):
    """Four Runners whose mailboxes are slices of one buffer, a fixed stride apart."""
    from sgl_nvidia_mega.deepseek_v41.sm103 import all_reduce_mhc, wo_b_publish

    values = 3 * TP * WIDE * HIDDEN
    regions, made = [], {}
    store = local_store(TP, values * 2)
    wo_b_publish.stmc_bf16x8 = all_reduce_mhc.stmc_bf16x8 = store

    def rendezvous(tensor, group):
        base = next(r for r in regions if r.data_ptr() <= tensor.data_ptr()
                    < r.data_ptr() + r.numel() * 2)  # fmt: skip
        return SimpleNamespace(multicast_ptr=base.data_ptr())

    runners = []
    for rank in range(TP):
        made[rank] = 0

        def empty(shape, dtype, device, rank=rank):
            if made[rank] == len(regions):
                regions.append(torch.empty(TP * values, dtype=dtype, device=device))
            region = regions[made[rank]]
            made[rank] += 1
            return region[rank * values :][: math.prod(shape)].view(shape)

        all_reduce_mhc.symm_mem = SimpleNamespace(empty=empty, rendezvous=rendezvous)
        all_reduce_mhc.dist = SimpleNamespace(
            get_world_size=lambda group: TP,
            get_rank=lambda group: group,
            barrier=lambda group: None,
        )
        runners.append(new_runner(rank, rank, deadline_s))
    return runners


def torch_boundary(partials, a):
    """The hop's streams in torch, rounded to BF16 where the consumer rounds: the FP32
    sum of the partials in its order, then the post mix."""
    p = [x.float() for x in partials]
    y = ((p[0] + p[1]) + (p[2] + p[3])).bfloat16().float()
    mixed = a.post[:, :, None] * y[:, None]
    for source in range(HC):
        mixed = mixed + a.residual[:, source, None].float() * a.comb[:, source, :, None]
    return mixed.bfloat16()


def torch_norm(streams, a):
    """The next input of ``streams``: their collapse and norm. A hop's normalized output
    is checked against its own streams, because the collapse can cancel and turn one
    BF16 rounding of a stream into a large relative difference."""
    collapsed = torch.zeros_like(streams[:, 0], dtype=torch.float32)
    for target in range(HC):
        collapsed = collapsed + streams[:, target].float() * a.pre[:, target, None]
    collapsed = collapsed.bfloat16().float()
    inverse = torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + EPS)
    return (collapsed * inverse * a.norm.float()).bfloat16()


def emulate(args):
    main = torch.cuda.Stream()  # graphs cannot be captured on the default stream
    torch.cuda.set_stream(main)
    runners = emulated_runners(args.deadline)
    ranks = [
        Rank(r, runners[r], torch.cuda.Stream(), args.layers, args.rows, args.seed)
        for r in range(TP)
    ]

    def join():
        for r in ranks:
            main.wait_stream(r.stream)

    def on_each(fn):
        """``fn(rank)`` on every rank's stream, all after what came before."""
        out = []
        for r in ranks:
            with torch.cuda.stream(r.stream):
                r.stream.wait_stream(main)
                out.append(fn(r))
        join()
        return out

    def step(rows):
        """Per layer: every rank publishes, then every rank collects. A consumer that
        polls for a peer holds the SMs the peer's GEMM needs, so none starts early."""
        out = []
        for layer in range(args.layers):

            def publish(r, layer=layer):
                a = r.inputs[rows][layer]
                return r.runner.publish_wo_b(r.linears[layer], r.quantized(a))

            partials = on_each(publish)

            def collect(r, layer=layer, partials=partials):
                a = r.inputs[rows][layer]
                return r.runner.hop_a(
                    partials[r.rank], a.residual, a.post, a.comb, a.pre, a.norm, EPS
                )

            out.append((partials, on_each(collect)))
        return out

    tally = Tally()

    def check(rows, out):
        for layer, (partials, got) in enumerate(out):
            a = ranks[0].inputs[rows][layer]
            want = torch_boundary(partials, a)
            for streams, normed in got:
                tally.add((streams, normed), (want, torch_norm(streams, a)))

    graphs = {}
    for rows in args.rows:
        on_each(lambda r, rows=rows: r.load(rows))
        step(rows)  # eager first: every kernel loaded before capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main):
            out = step(rows)
        graphs[rows] = graph, out

    start = time.time()
    for replay in range(args.replays):
        rows = random.choice(args.rows)
        on_each(lambda r, rows=rows: r.load(rows))
        graphs[rows][0].replay()
        check(rows, graphs[rows][1])
        if replay % 50 == 49:
            torch.cuda.synchronize()
    unequal, wrong = tally.read()
    print(
        f"emulate: {args.replays} replays x {args.layers} hops x {TP} ranks, rows "
        f"{args.rows}, {time.time() - start:.0f} s: {tally.values} values, "
        f"{unequal} differ, {wrong} wrong",
        flush=True,
    )

    # negative control: rank 1's publish is lost and an old fragment is in its slot
    rows = args.rows[-1]
    on_each(lambda r: r.load(rows))
    hop = runners[0].hop_for(rows)
    a = [r.inputs[rows][0] for r in ranks]
    partials = on_each(
        lambda r: r.runner.publish_wo_b(r.linears[0], r.quantized(a[r.rank]))
    )
    hop._mailbox[int(hop._stage_state[0]), 1, 0, :8] = 1e2
    got = on_each(
        lambda r: r.runner.hop_a(
            partials[r.rank],
            a[0].residual,
            a[0].post,
            a[0].comb,
            a[0].pre,
            a[0].norm,
            EPS,
        )
    )
    tally.add(got[0], (torch_boundary(partials, a[0]), torch_norm(got[0][0], a[0])))
    caught = tally.read()[1] - wrong
    print(f"emulate control: a planted stale fragment gives {caught} wrong values")
    return wrong > 0 or unequal > tally.values * 1e-3 or caught == 0


# ------------------------------------------------------------------------- four GPUs


def init_tp():
    import sglang.srt.distributed.parallel_state as ps
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.runtime_context import get_parallel

    local_rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != TP:
        raise SystemExit(f"run under torchrun --nproc_per_node {TP}")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    # SGLang's push plane, which its fused all-reduce kernels stage through
    comm = CustomAllReduceV2(
        coord.cpu_group,
        torch.device("cuda", local_rank),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=4 << 20,
        max_push_blocks=512,
    )
    if comm.disabled:
        raise RuntimeError("SGLang's push plane is unavailable")
    return coord, comm


def stock_hops(comm, a, partial):
    """SGLang's kernels on hop A's and hop B's inputs: (streams, normalized) of each."""
    from sglang.kernels.ops.communication import fused_all_reduce

    push = fused_all_reduce.push
    mix = (a.residual, a.post, a.comb, a.pre, a.norm, EPS)
    hop_a = push.all_reduce_mhc_post_combine_norm(
        comm.obj, partial, *mix, cluster_size=5
    )
    hop_b = push.moe_finalize_all_reduce_mhc_post_combine_norm(
        comm.obj, a.gemm2, a.idx, a.weights, a.shared, *mix, cluster_size=5
    )
    return hop_a[1:], hop_b[1:]


def total(value, group):
    t = torch.tensor([value], dtype=torch.int64, device="cuda")
    dist.all_reduce(t, group=group)
    return int(t)


def parity(args, coord, comm, rank, me):
    log = print if rank == 0 else (lambda *a, **k: None)
    skews = random.Random(args.seed * 77 + rank)  # each rank its own delays
    order = random.Random(args.seed)  # the same graph order on every rank
    tallies = {rows: (Tally(), Tally()) for rows in args.rows}
    graphs = {}
    for rows in args.rows:
        for skew in (False, True):
            me.load(rows)
            out = me.hops(rows, skew)
            for a, o in zip(me.inputs[rows], out):
                stock_hops(comm, a, o[0])
            torch.cuda.synchronize()
            dist.barrier(group=coord.cpu_group)
            graph, out = me.capture(lambda: me.hops(rows, skew))
            reference, want = me.capture(
                lambda: [
                    stock_hops(comm, a, o[0]) for a, o in zip(me.inputs[rows], out)
                ]
            )
            graphs[rows, skew] = (graph, out, reference, want)
    keys = list(graphs)
    start = time.time()

    def check(key):
        _, out, reference, want = graphs[key]
        reference.replay()
        hops = zip(me.inputs[key[0]], out, want)
        for a, (_, hop_a, hop_b), wanted in hops:
            for tally, got, (streams, _) in zip(
                tallies[key[0]], (hop_a, hop_b), wanted
            ):
                tally.add(got, (streams, torch_norm(got[0], a)))

    replays = {rows: 0 for rows in args.rows}
    for step in range(args.replays // 2):
        # two graphs of different widths back to back: no collective of SGLang's between
        first = keys[order.randrange(len(keys))]
        second = keys[order.randrange(len(keys))]
        while second[0] == first[0]:
            second = keys[order.randrange(len(keys))]
        for key in (first, second):
            me.load(key[0])
        torch.cuda._sleep(skews.randrange(1, args.max_skew_us) * SLEEP_PER_US)
        for key in (first, second):
            graphs[key][0].replay()
            replays[key[0]] += 1
        for key in (first, second):
            check(key)
        if step % 50 == 49:
            torch.cuda.synchronize()
        if step % 500 == 499:
            wrong = sum(t.read()[1] for pair in tallies.values() for t in pair)
            log(f"parity: {2 * step + 2} replays, {time.time() - start:.0f} s, "
                f"rank 0 wrong values {wrong}", flush=True)  # fmt: skip
    failed = 0
    for rows, (hop_a, hop_b) in tallies.items():
        for name, tally in (("hop A", hop_a), ("hop B", hop_b)):
            unequal, wrong = (total(v, coord.device_group) for v in tally.read())
            values = tally.values * TP
            bad = wrong > 0 or unequal > values * 1e-3
            failed += bad
            log(f"parity rows={rows:2d} {name}: {replays[rows]} replays x {args.layers} "
                f"layers, {values} values, {unequal} differ in rounding, {wrong} wrong "
                f"{'FAIL' if bad else 'ok'}", flush=True)  # fmt: skip

    # negative control, last because it leaves the mailbox dirty
    rows = max(args.rows)
    hop = me.runner.hop_for(rows)
    torch.cuda.synchronize()
    if rank == 0:
        hop._mailbox[int(hop._stage_state[0]), 1, 0, :8] = 1e4
    before = tallies[rows][0].read()[1]
    me.load(rows)
    torch.cuda.synchronize()
    dist.barrier(group=coord.cpu_group)
    if rank == 1:
        torch.cuda._sleep(20_000 * SLEEP_PER_US)
    graphs[rows, False][0].replay()
    check((rows, False))
    caught = total(tallies[rows][0].read()[1] - before, coord.device_group)
    log(f"parity control: a planted stale fragment gives {caught} wrong values "
        f"{'ok' if caught else 'FAIL'}", flush=True)  # fmt: skip
    return failed + (caught == 0)


def timing(args, coord, comm, rank, me):
    import flashinfer
    from sglang.kernels.ops.communication import fused_all_reduce
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    from sgl_nvidia_mega.deepseek_v41.sm103.attention import wo_a

    log = print if rank == 0 else (lambda *a, **k: None)
    gen = torch.Generator("cuda").manual_seed(rank)
    layers = 40
    linears = [make_linear(gen) for _ in range(layers)]
    wo_as = [
        (torch.randn(2, 1024, 4096, device="cuda", generator=gen) / 64).bfloat16()
        for _ in range(layers)
    ]
    router = (torch.randn(384, HIDDEN, device="cuda", generator=gen) / 71).bfloat16()
    wo_a.precompile(WIDE, skip_rope=True)
    wo_a.precompile(SMALL, skip_rope=True, row_tile_scales=True)

    def chain(rows, wide, tiny_router, o, a):
        # aligns the ranks: the span starts when this one ends
        mix = (a.residual, a.post, a.comb, a.pre, a.norm, EPS)
        push = fused_all_reduce.push.all_reduce_mhc_post_combine_norm
        push(comm.obj, a.shared, *mix, cluster_size=5)
        for linear, w in zip(linears, wo_as):
            q = wo_a.fused_rope_wo_a(o, w, skip_rope=True)
            if wide:
                partial = me.runner.publish_wo_b(linear, q)
                normed = me.runner.hop_a(partial, *mix)[1]
            else:
                partial = stock(linear, q)
                normed = push(comm.obj, partial, *mix, cluster_size=5)[2]
            # past 16 rows SGLang's router is cuBLAS, a full wait; tiny_gemm_bf16 is a
            # programmatic dependent and may start under the hop's tail
            if tiny_router:
                tiny_gemm_bf16(normed, router, out_dtype=torch.float32)
            else:
                linear_bf16_fp32(normed, router)

    def spans(prof, count):
        """Per replay: us from the aligning all-reduce's end to the last kernel's end."""
        events = [e for e in prof.events() if e.device_type.name == "CUDA"]
        kernels = sorted(
            (e.time_range.start, e.time_range.end, e.name)
            for e in events
            if not e.name.startswith(("Memcpy", "Memset"))
        )
        size, rest = divmod(len(kernels), count)
        if rest:
            raise RuntimeError(f"{len(kernels)} kernels over {count} replays")
        groups = [kernels[i * size :][:size] for i in range(count)]
        return [max(k[1] for k in g) - g[0][1] for g in groups], groups[count // 2]

    activity = [torch.profiler.ProfilerActivity.CUDA]
    for rows in [r for r in args.rows if r > SMALL]:
        me.load(rows)
        a = me.inputs[rows][0]
        o = torch.randn(rows, 2, 4096, device="cuda", generator=gen).bfloat16()
        with torch.inference_mode(False), torch.no_grad(), flashinfer.autotune(True):
            stock(linears[0], wo_a.fused_rope_wo_a(o, wo_as[0], skip_rope=True))
        arms = {}
        for name, wide, tiny in (
            ("stock", False, False),
            ("hop_a_wide", True, False),
            ("stock+tiny_router", False, True),
            ("hop_a_wide+tiny_router", True, True),
        ):
            chain(rows, wide, tiny, o, a)
            torch.cuda.synchronize()
            dist.barrier(group=coord.cpu_group)
            arms[name], _ = me.capture(
                lambda wide=wide, tiny=tiny: chain(rows, wide, tiny, o, a)
            )
        result = {name: [] for name in arms}
        for _ in range(args.rounds):  # the arms take turns
            for name, graph in arms.items():
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                dist.barrier(group=coord.cpu_group)
                with torch.profiler.profile(activities=activity) as prof:
                    for _ in range(10):
                        graph.replay()
                    torch.cuda.synchronize()
                times, sample = spans(prof, 10)
                result[name] += times[1:]
                if rank == 0 and len(result[name]) == 9 and rows in (18, 48):
                    base = sample[0][1]
                    for s, e, kernel in sample[41:49]:
                        log(f"  {name} rows={rows} {s - base:8.2f} {e - base:8.2f} "
                            f"{kernel[:70]}")  # fmt: skip
        stock_us = statistics.median(result["stock"])
        for name, times in result.items():
            us = statistics.median(times)
            log(f"timing rows={rows} {name}: {us / layers:.2f} us/layer "
                f"({min(times) / layers:.2f}-{max(times) / layers:.2f}), "
                f"{us - stock_us:+.0f} us over {layers} layers", flush=True)  # fmt: skip


def main():
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--emulate", action="store_true")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--rows", type=ints, default=[6, 12, 18, 24, 30, 36, 42, 48])
    p.add_argument("--layers", type=int, default=5, help="hop pairs per parity graph")
    p.add_argument("--replays", type=int, default=6000)
    p.add_argument("--max-skew-us", type=int, default=200)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--deadline", type=float, default=20.0)
    args = p.parse_args()
    random.seed(args.seed)
    with torch.inference_mode():
        if args.emulate:
            raise SystemExit(int(emulate(args)))
        coord, comm = init_tp()
        # graphs cannot be captured on the default stream: everything runs on this one
        torch.cuda.set_stream(torch.cuda.Stream())
        rank = coord.rank_in_group
        if rank == 0:
            print(f"# {torch.cuda.get_device_name()} x{TP} {args}", flush=True)
        runner = new_runner(rank, coord.device_group, args.deadline)
        me = Rank(rank, runner, torch.cuda.current_stream(), args.layers, args.rows,
                  args.seed)  # fmt: skip
        # timing first: parity's control leaves a mailbox dirty
        if args.timing:
            timing(args, coord, comm, rank, me)
        failed = parity(args, coord, comm, rank, me) if args.parity else 0
        if rank == 0:
            print("FAILED" if failed else "passed", flush=True)
    dist.barrier(group=coord.cpu_group)
    dist.destroy_process_group()
    raise SystemExit(int(failed > 0))


if __name__ == "__main__":
    main()
