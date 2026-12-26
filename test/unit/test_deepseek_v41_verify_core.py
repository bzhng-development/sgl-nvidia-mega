# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot attn_verify_core: where a step takes it (CPU), and its kernel against an fp64
attention over the V4 rows it reads, live and replayed from a CUDA graph (needs CUDA)."""

import importlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.attention import chain
from sgl_nvidia_mega.deepseek_v41.sm103.attention import swapab
from sgl_nvidia_mega.deepseek_v41.sm103.attention import verify_core as kernel

step_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")
attention_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention")
SCALE = 512**-0.5
INF = float("inf")


def _caches(width=584, page=256, window=128, extra=512, dtype=torch.int32):
    pool = torch.zeros(2, page, 1, width, dtype=torch.uint8)
    lengths = torch.zeros(3, dtype=torch.int32)
    ids = torch.zeros(3, 1, window, dtype=dtype)
    if extra is None:
        return kernel.Caches(pool, ids, lengths, None, None, None)
    return kernel.Caches(
        pool, ids, lengths, pool, torch.zeros(3, 1, extra, dtype=dtype), lengths
    )


def test_the_slot_is_default_on_and_needs_the_chain(monkeypatch):
    assert "attn_verify_core" in runtime.DEFAULT_ON_SLOTS
    assert "attn_verify_core" in runtime.NUMERICS_CHANGE_SLOTS
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"attn_verify_core"}))
    assert any("needs slot 'attn'" in r for r in runtime.slot_reasons())


@pytest.mark.parametrize(
    "heads, kwargs, why",
    [
        (16, {}, ""),
        (16, {"extra": None}, ""),
        (16, {"window": 100, "extra": 256}, ""),
        (8, {}, "8 local heads"),
        (16, {"width": 528}, "window rows of 528 B"),
        (16, {"page": 200}, "window page of 200 tokens"),
        (16, {"window": 192}, "192 window indices"),
        (16, {"extra": 1024}, "1024 compressed indices"),
        (16, {"dtype": torch.int64}, "window indices torch.int64"),
    ],
)
def test_the_kernel_names_what_it_cannot_take(heads, kwargs, why):
    got = kernel.reason(heads, _caches(**kwargs))
    assert got.startswith(why) and bool(got) == bool(why)


def _step(verify_core=True, heads=16):
    attn = SimpleNamespace(
        layer_id=3,
        compress_ratio=1,
        n_local_heads=heads,
        indexer=None,
        compressor=None,
        alt_streams=None,
        use_fused_wo_a=False,
        freqs_cis=torch.ones(4, 32, dtype=torch.complex64),
    )
    with (
        mock.patch.object(chain, "ChainOps", lambda *a, **k: SimpleNamespace()),
        mock.patch.object(chain, "swapab_applies", return_value=True),
    ):
        return step_mod.AttentionStep(
            attn, chain_ops=True, kv_before_wait=True, verify_core=verify_core
        )


@pytest.mark.parametrize("verify_core, heads", [(True, 16), (True, 8), (False, 16)])
def test_only_16_local_heads_with_the_slot_take_it(verify_core, heads):
    st = _step(verify_core, heads)
    with (
        mock.patch.object(chain, "verify_core_takes", return_value=True),
        mock.patch.object(chain, "verify_core_caches", return_value="caches"),
    ):
        want = "caches" if verify_core and heads == 16 else None
        assert st.verify_caches(24, None, None) == want


def _fb_view(decode=True, window=None):
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

    mode = SimpleNamespace(is_decode=lambda: decode, is_target_verify=lambda: False)
    pool = SimpleNamespace(request_window=window, uniform_fp8=False)
    meta = SimpleNamespace(
        core_attn_metadata=DSV4AttnMetadata.__new__(DSV4AttnMetadata)
    )
    return SimpleNamespace(forward_mode=mode), SimpleNamespace(
        kv_pool=pool, metadata=meta
    )


def test_the_row_bounds():
    lo, hi = chain.VERIFY_CORE_MIN_ROWS, chain.VERIFY_CORE_MAX_ROWS
    fb, view = _fb_view()
    assert [chain.verify_core_takes(r, fb, view) for r in (lo - 1, lo, hi, hi + 1)] == [
        False,
        True,
        True,
        False,
    ]
    assert not chain.verify_core_takes(lo, *_fb_view(decode=False))
    assert not chain.verify_core_takes(lo, *_fb_view(window=object()))


@pytest.mark.parametrize("own_index", [False, True])
def test_the_gathers_before_the_wait_follow_the_rows(own_index):
    attn = SimpleNamespace(
        n_local_heads=16, softmax_scale=SCALE, _local_attn_sink=lambda heads: None
    )
    extra, window = (
        chain.VERIFY_CORE_EARLY_EXTRA_ROWS,
        chain.VERIFY_CORE_EARLY_WINDOW_ROWS,
    )
    got = {}
    for rows in (extra, extra + 1, window, window + 1):
        with (
            mock.patch.object(kernel, "verify_core") as launched,
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
        ):
            chain.verify_core_decode(
                attn,
                None,
                torch.empty(rows, 1),
                None,
                None,
                kv_before_wait=True,
                extra_after_wait=own_index,
            )
        kwargs = launched.call_args.kwargs
        got[rows] = (kwargs["early_window"], kwargs["early_extra"])
    assert got == {
        extra: (True, not own_index),
        extra + 1: (True, False),
        window: (True, False),
        window + 1: (False, False),
    }


def test_a_step_it_takes_builds_no_flashmla_schedule():
    st = _step()
    state = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=3,
            end_layer=4,
            layers={3: SimpleNamespace(self_attn=st.attn)},
        ),
        bound={"attention": {3: st}},
        fb=None,
    )
    sched = "sgl_nvidia_mega.deepseek_v41.attention.sched_ahead.sglang_takes_swapab"
    with (
        mock.patch.object(st, "takes_swapab", return_value=False),
        mock.patch(sched, return_value=False),
    ):
        for caches, flashmla in (("caches", False), (None, True)):
            with mock.patch.object(st, "verify_caches", return_value=caches):
                assert attention_mod._runs_flashmla(state, None, 48, 1) is flashmla


def test_a_declined_call_falls_back_and_is_logged_once(caplog):
    attn = SimpleNamespace(layer_id=3, compress_ratio=1, n_local_heads=16)
    chain._verify_core_declines.clear()
    with (
        mock.patch.object(chain, "resolve_caches", return_value=_caches(width=528)),
        caplog.at_level("INFO"),
    ):
        assert chain.verify_core_caches(attn, None, 24) is None
        assert chain.verify_core_caches(attn, None, 24) is None
    assert caplog.text.count("attn_verify_core declines") == 1


# ---- the kernel

needs_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="needs an SM103 device",
)


def _pool(tokens, page, spread):
    """(V4 pages of random rows, whose 64-column tiles differ in scale by e^spread, the
    fp32 rows they hold)."""
    pages = -(-tokens // page)
    n = pages * page
    tile = torch.exp(torch.randn(n, 8, device="cuda") * spread)
    x = torch.randn(n, 512, device="cuda") * tile.repeat_interleave(64, 1)
    nope, rope = x[:, :448].reshape(n, 7, 64), x[:, 448:].bfloat16()
    exponent = torch.ceil(torch.log2(nope.abs().amax(-1) / 448))
    scale = torch.exp2(exponent)[..., None]
    codes = (nope / scale).to(torch.float8_e4m3fn)
    rows = torch.cat([(codes.float() * scale).view(n, 448), rope.float()], 1)
    raw = torch.zeros(pages, page * 584 + 256, dtype=torch.uint8, device="cuda")
    data = [codes.view(torch.uint8).view(n, 448), rope.view(torch.uint8)]
    raw[:, : page * 576] = torch.cat(data, 1).view(pages, -1)
    scales = torch.zeros(n, 8, dtype=torch.uint8, device="cuda")
    scales[:, :7] = (exponent + 127).to(torch.uint8)
    raw[:, page * 576 : page * 584] = scales.view(pages, -1)
    stride = raw.shape[1]
    return raw.as_strided((pages, page, 1, 584), (stride, 584, 584, 1)), rows


def _reference(q, freqs, positions, sink, ranges):
    x = q.float().clone()
    cos, sin = freqs[positions][:, None, 0::2], freqs[positions][:, None, 1::2]
    real, imag = x[..., 448::2].clone(), x[..., 449::2].clone()
    x[..., 448::2] = real * cos - imag * sin
    x[..., 449::2] = real * sin + imag * cos
    x = x.bfloat16().double()
    keys, valid = [], []
    for rows, indices, lengths in ranges:
        i = indices.squeeze(1).long()
        ok = (i >= 0) & (torch.arange(i.shape[1], device="cuda") < lengths[:, None])
        keys.append(rows[i.clamp(min=0)].double())
        valid.append(ok)
    k, ok = torch.cat(keys, 1), torch.cat(valid, 1)
    score = torch.einsum("bhd,bkd->bhk", x, k) * SCALE
    score = score.masked_fill(~ok[:, None], -INF)
    sinks = sink[None, :, None].expand(len(q), -1, 1).double()
    p = torch.cat([score, sinks], -1).softmax(-1).nan_to_num(0.0)
    return torch.einsum("bhk,bkd->bhd", p[..., :-1], k)


def _error(out, want):
    norm = want.norm(dim=-1)
    error = (out.double() - want).norm(dim=-1)
    assert out.isfinite().all() and not error[norm == 0].any()
    return (error / norm.clamp(min=1e-30))[norm > 0]


class _Inputs:
    def __init__(self, rows, page, seed=0):
        torch.manual_seed(seed)
        angles = torch.rand(4096, 32, device="cuda") * 6.3
        self.freqs = torch.stack([angles.cos(), angles.sin()], -1).flatten(-2)
        self.swa, self.swa_rows = _pool(1024, 256, 0.5)
        self.extra, self.extra_rows = _pool(20000, page, 1.5)
        self.rows = rows
        self.draw("full")

    def draw(self, case):
        rows = self.rows
        q = torch.randn(rows, 16, 512, device="cuda")
        # some heads sharp, some flat
        self.q = (q * torch.linspace(0.25, 8, 16, device="cuda")[:, None]).bfloat16()
        self.positions = torch.randint(0, 4096, (rows,), device="cuda")
        start = torch.randint(0, 896, (rows, 1, 1), device="cuda")
        self.ids = (start + torch.arange(128, device="cuda")).int()
        picks = [torch.randperm(20000, device="cuda")[:512] for _ in range(rows)]
        self.extra_ids = torch.stack(picks).int()[:, None]
        self.lengths = torch.full((rows,), 128, device="cuda", dtype=torch.int32)
        self.extra_lengths = torch.full_like(self.lengths, 512)
        self.sink = torch.randn(16, device="cuda") * 3
        if case == "masked":
            for ids in (self.ids, self.extra_ids):
                ids.masked_fill_(torch.rand(ids.shape, device="cuda") < 0.3, -1)
        elif case == "short":
            self.lengths = torch.randint(0, 129, (rows,), device="cuda").int()
            self.extra_lengths = torch.randint(0, 513, (rows,), device="cuda").int()
        elif case == "no_sink":
            self.sink.fill_(-INF)
        elif case == "empty":
            self.lengths.zero_()
            self.extra_lengths.zero_()

    def extra_range(self, sparse):
        if not sparse:
            return (None,) * 3
        return self.extra, self.extra_ids, self.extra_lengths

    def core(self, sparse, **kwargs):
        caches = kernel.Caches(
            self.swa, self.ids, self.lengths, *self.extra_range(sparse)
        )
        return kernel.verify_core(
            self.q, self.freqs, self.positions, self.sink, caches, SCALE, **kwargs
        )

    def swapab(self, sparse):
        return swapab.swapab_attention(
            self.q[:, None],
            self.swa,
            self.ids,
            self.lengths,
            self.sink,
            *self.extra_range(sparse),
            max_rows=64,
            q_rope=(self.freqs, self.positions),
        )

    def reference(self, sparse):
        ranges = [(self.swa_rows, self.ids, self.lengths)]
        if sparse:
            ranges.append((self.extra_rows, self.extra_ids, self.extra_lengths))
        return _reference(self.q, self.freqs, self.positions, self.sink, ranges)


@needs_sm103
@pytest.mark.parametrize("page", [128, 256])
@pytest.mark.parametrize("rows", [1, 6, 12, 18, 24, 30, 36, 42, 48])
def test_the_core_matches_an_fp64_attention(rows, page):
    """Within the spec's tolerance of fp64 and of swap-AB's own error, the same bits
    whichever ranges are gathered before the wait."""
    from sgl_nvidia_mega.deepseek_v41.spec import NUMERICS

    limit = NUMERICS.tolerances["attn.verify_core.rel_fp64"]
    inputs = _Inputs(rows, page, seed=rows)
    for case in ("full", "masked", "short", "no_sink", "empty"):
        inputs.draw(case)
        for sparse in (True, False):
            want = inputs.reference(sparse)
            out = inputs.core(sparse)
            for kwargs in (
                {"early_window": True},
                {"early_window": True, "early_extra": True, "trigger": 0},
            ):
                assert torch.equal(out, inputs.core(sparse, **kwargs)), case
            error = _error(out, want)
            other = _error(inputs.swapab(sparse), want)
            if case == "empty":
                assert not out.any()
                continue
            assert error.max() < limit, (case, sparse)
            assert error.mean() < 1.5 * other.mean(), (case, sparse)


@needs_sm103
def test_an_infinite_sink_gives_zeros():
    inputs = _Inputs(6, 256)
    inputs.sink[3] = INF
    out = inputs.core(True)
    assert not out[:, 3].any() and out[:, 2].any()


@needs_sm103
@pytest.mark.parametrize("rows", [18, 48])
@pytest.mark.parametrize("sparse", [True, False])
def test_a_replayed_graph_follows_its_inputs(rows, sparse):
    inputs = _Inputs(rows, 256)
    names = (
        "q",
        "positions",
        "ids",
        "extra_ids",
        "lengths",
        "extra_lengths",
        "sink",
    )
    held = {name: getattr(inputs, name) for name in names}
    inputs.core(sparse, early_window=True, early_extra=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [
            inputs.core(sparse, early_window=True, early_extra=True) for _ in range(4)
        ]
    for case in ("full", "masked", "short", "no_sink", "empty", "full"):
        inputs.draw(case)
        want = inputs.core(sparse)
        for name, tensor in held.items():
            tensor.copy_(getattr(inputs, name))
        graph.replay()
        assert all(torch.equal(out, want) for out in captured), case
