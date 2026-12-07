"""Deterministic CPU unit tests for Engine P1 early stop and P2 commit-denoise fusion."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dllm.config import BLOCK, EOS, MASK
from dllm.engine import Engine

VOCAB = 151_936
PAD_LOGIT = -10.0


def make_logits(rows: int) -> torch.Tensor:
    return torch.full((rows, VOCAB), PAD_LOGIT, dtype=torch.float32)


def set_row_guess(row_logits: torch.Tensor, token: int, confident: bool) -> None:
    """Make `token` the top prediction with softmax prob > 0.9 (True) or ~0.5 (False)."""
    if confident:
        row_logits[token] = 5.0
    else:
        other = 11 if token != 11 else 12
        row_logits[token] = 0.05
        row_logits[other] = 0.0


class FakeRotary(nn.Module):
    def forward(self, weight: torch.Tensor, positions: torch.Tensor):
        cap = positions.shape[1]
        c = torch.ones((1, cap, 128), device=weight.device, dtype=weight.dtype)
        s = torch.zeros((1, cap, 128), device=weight.device, dtype=weight.dtype)
        return c, s


class FakeModel:
    def __init__(self) -> None:
        embed = SimpleNamespace(weight=torch.zeros((VOCAB, 16), dtype=torch.bfloat16))
        self.model = SimpleNamespace(
            embed_tokens=embed,
            layers=[],
            rotary_emb=FakeRotary(),
            norm=SimpleNamespace(weight=torch.ones(16, dtype=torch.bfloat16)),
        )
        self.config = SimpleNamespace(rms_norm_eps=1e-6)
        self.generation_config = SimpleNamespace(eos_token_id=EOS)


def make_engine(
    forward_fn,
    *,
    mode: str = "dllm",
    capacity: int = 256,
    early_stop: bool = True,
    p2: bool = False,
) -> Engine:
    engine = Engine(
        FakeModel(),
        mode=mode,
        capacity=capacity,
        graphs=False,
        early_stop=early_stop,
        p2=p2,
    )
    engine.net.forward = forward_fn
    return engine


def test_p2_rejected_in_ar_mode() -> None:
    with pytest.raises(ValueError, match="dllm"):
        Engine(FakeModel(), mode="ar", p2=True, graphs=False)


def test_p1_eos_window0_skips_rest_of_block_and_commit() -> None:
    """P1 stops as soon as EOS has no MASK ahead of it; --no-p1 finishes block + commit."""

    def forward(ids, length, last_only=False, packed=True, **kwargs):
        out = make_logits(len(ids))
        # Block slot i reads row max(i - 1, 0): fill slot 1 with 42, slot 2 with EOS, rest confident.
        set_row_guess(out[0], 42, True)
        set_row_guess(out[1], EOS, True)
        for r in range(2, BLOCK):
            set_row_guess(out[r], 100 + r, True)
        return out

    # Single-token prompt -> block 0 window 0 covers [0, 8), slot 1 = 42, slot 2 = EOS.
    ids = torch.tensor([10], dtype=torch.long)
    p1 = make_engine(forward, early_stop=True)
    no_p1 = make_engine(forward, early_stop=False)
    out_p1 = p1.generate(ids, max_new_tokens=64, tau=0.9)
    out_no = no_p1.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p1, out_no)
    assert out_p1.tolist() == [10, 42, EOS]
    assert p1.stats.denoise == 1  # window 0 pass 0 commits EOS with no prior MASK
    assert p1.stats.commit == 0
    assert no_p1.stats.denoise == 4  # finishes windows 0..3
    assert no_p1.stats.commit == 1   # plus the commit pass


def test_p1_waits_for_mask_hole_before_eos() -> None:
    """Neither P1 nor finish-block stops until all MASKs before EOS are resolved."""

    def forward(ids, length, last_only=False, packed=True, **kwargs):
        out = make_logits(len(ids))
        # Prompt is 8 tokens -> window 1 covers slots [8, 16).
        # Pass 0: slot 8 (from row 7) is hesitant (~0.5), slot 10 (from row 9) is confident EOS.
        # Because slot 8 stays MASK on pass 0 (slot 9 becomes top-1 or wait: force slot 8 unconfident and
        # slot 10 confident, while window max tie/forced picks slot 10 or slot 8? Give slot 9 even higher prob
        # so slot 9 and 10 commit on pass 0 while slot 8 stays MASK until pass 1!).
        if ids[8].item() == MASK:
            set_row_guess(out[7], 701, False)  # p ~ 0.506
            set_row_guess(out[8], 702, True)   # p > 0.9
            set_row_guess(out[9], EOS, True)   # p > 0.9, so slot 10 gets EOS while slot 8 is MASK!
            for r in range(10, 15):
                set_row_guess(out[r], 710 + r, True)
        else:
            for r in range(7, BLOCK):
                set_row_guess(out[r], 720 + r, True)
        return out

    ids = torch.arange(100, 108, dtype=torch.long)
    p1 = make_engine(forward, early_stop=True)
    no_p1 = make_engine(forward, early_stop=False)
    out_p1 = p1.generate(ids, max_new_tokens=64, tau=0.9)
    out_no = no_p1.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p1, out_no)
    assert out_p1.tolist()[8:] == [701, 702, EOS]
    assert p1.stats.denoise == 2
    assert p1.stats.commit == 0
    assert no_p1.stats.denoise == 4
    assert no_p1.stats.commit == 1


def _two_block_forward(
    *,
    t0_guess: int,
    t0_actual: int,
    w0_all_fast: bool,
    eos_in_next_w0: bool = False,
    calls: list | None = None,
    state: dict | None = None,
):
    """Rule-driven block-causal fake SinglePass for testing P2 hit/miss/EOS/shapes."""

    def forward(ids, length, last_only=False, packed=True, **kwargs):
        m = len(ids)
        start_val = int(state["net"].start) if state and "net" in state else None
        if start_val is not None:
            eff_len = len(ids) if length is None else length
            assert eff_len >= start_val + m, f"length {eff_len} < start {start_val} + m {m}"
        if calls is not None:
            calls.append(
                {
                    "m": m,
                    "start": start_val,
                    "length": length,
                    "packed": packed,
                    "stock_attention": bool(kwargs.get("stock_attention", False)),
                    "skip_head": bool(kwargs.get("skip_head", False)),
                    "ids": ids.tolist(),
                }
            )
        if kwargs.get("skip_head"):
            return torch.empty((0,), dtype=torch.float32)
        out = make_logits(m)
        if m == 64 and packed:
            # Causal boundary check: block b logits MUST ignore ids[32:]
            out[:32] = _forward32(ids[:32], is_p2_b0=True)
            out[32:] = _forward32(ids[32:], is_p2_b0=False)
            return out
        return _forward32(ids, is_p2_b0=None)

    def _forward32(ids32: torch.Tensor, is_p2_b0: bool | None) -> torch.Tensor:
        out = make_logits(len(ids32))
        if len(ids32) != BLOCK:
            # Prompt prefill: seed last row with token 501
            for r in range(len(ids32)):
                set_row_guess(out[r], 501 + r, True)
            return out
        has_mask = (ids32 == MASK).any().item()
        t0 = ids32[0].item()
        # Distinguish block 0 vs block 1 by whether block 1 started with t0_actual / t0_guess.
        in_block1 = t0 in (t0_guess, t0_actual) and (ids32[:4] != torch.arange(10, 14)).any().item()
        if not in_block1:
            # Block 0
            for r in range(BLOCK - 1):
                set_row_guess(out[r], 200 + r, True)
            # Last row: guess during denoise vs actual on commit (when no MASK left)
            set_row_guess(out[BLOCK - 1], t0_guess if has_mask else t0_actual, True)
            return out
        # Block 1: dependent on t0 so miss path diverges if not rolled back!
        base = 300 if t0 == t0_actual else 900
        if eos_in_next_w0 and t0 == t0_actual:
            set_row_guess(out[0], 301, True)
            set_row_guess(out[1], EOS, True)
            for r in range(2, BLOCK):
                set_row_guess(out[r], base + r, True)
            return out
        if not w0_all_fast and ids32[2].item() == MASK:
            # Commit only slot 1 on first pass of block 1 window 0 (slot 2 waits for pass 1)
            set_row_guess(out[0], base + 1, True)
            for r in range(1, 7):
                set_row_guess(out[r], base + 1 + r, False)
        else:
            for r in range(BLOCK - 1):
                set_row_guess(out[r], base + 1 + r, True)
        set_row_guess(out[BLOCK - 1], 444 if t0 == t0_actual else 999, True)
        return out

    return forward


@pytest.mark.parametrize("w0_all_fast", [False, True])
def test_p2_hit_partial_and_full_window0(w0_all_fast: bool) -> None:
    calls: list = []
    state: dict = {}
    fwd = _two_block_forward(
        t0_guess=888, t0_actual=888, w0_all_fast=w0_all_fast, calls=calls, state=state
    )
    ids = torch.arange(10, 30, dtype=torch.long)  # 20 tokens -> block 0 denoises windows 2,3
    plain = make_engine(fwd, p2=False)
    p2_eng = make_engine(fwd, p2=True)

    calls.clear()
    state["net"] = plain.net
    out_plain = plain.generate(ids, max_new_tokens=64, tau=0.9)
    assert all(c["start"] == 0 for c in calls if c["m"] == 32 and c["ids"][:4] == [10, 11, 12, 13])

    calls.clear()
    state["net"] = p2_eng.net
    out_p2 = p2_eng.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert p2_eng.stats.p2_attempts == 1
    assert p2_eng.stats.p2_hits == 1
    assert p2_eng.stats.passes == plain.stats.passes - 1
    p2_calls = [c for c in calls if c["m"] == 64 and c["packed"]]
    assert len(p2_calls) == 1 and p2_calls[0]["start"] == 0 and p2_calls[0]["length"] >= 64
    if w0_all_fast:
        # Block 1 skipped window 0 completely: windows 1,2,3 (3 denoise) + commit = 4 passes after P2
        assert p2_eng.stats.denoise == plain.stats.denoise - 1


def test_p2_miss_discards_speculation_and_matches_plain() -> None:
    fwd = _two_block_forward(t0_guess=777, t0_actual=888, w0_all_fast=True)
    ids = torch.arange(10, 30, dtype=torch.long)
    plain = make_engine(fwd, p2=False)
    p2_eng = make_engine(fwd, p2=True)

    out_plain = plain.generate(ids, max_new_tokens=64, tau=0.9)
    out_p2 = p2_eng.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert 902 not in out_p2.tolist()
    assert 888 in out_p2.tolist()
    assert p2_eng.stats.p2_attempts == 1
    assert p2_eng.stats.p2_hits == 0
    assert p2_eng.stats.passes == plain.stats.passes


@pytest.mark.parametrize("t0_guess", [EOS, 777])
def test_p2_commit_stop_on_eos_seed(t0_guess: int) -> None:
    fwd = _two_block_forward(t0_guess=t0_guess, t0_actual=EOS, w0_all_fast=True)
    ids = torch.arange(10, 30, dtype=torch.long)
    plain = make_engine(fwd, p2=False)
    p2_eng = make_engine(fwd, p2=True)

    out_plain = plain.generate(ids, max_new_tokens=64, tau=0.9)
    out_p2 = p2_eng.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert out_p2[-1].item() == EOS
    assert len(out_p2) == 33
    assert p2_eng.stats.p2_attempts == 1
    assert p2_eng.stats.p2_hits == int(t0_guess == EOS)
    assert p2_eng.stats.passes == plain.stats.passes


@pytest.mark.parametrize("early_stop", [True, False])
def test_p2_hit_eos_in_next_window0(early_stop: bool) -> None:
    fwd = _two_block_forward(
        t0_guess=888, t0_actual=888, w0_all_fast=True, eos_in_next_w0=True
    )
    ids = torch.arange(10, 30, dtype=torch.long)
    plain = make_engine(fwd, early_stop=early_stop, p2=False)
    p2_eng = make_engine(fwd, early_stop=early_stop, p2=True)

    out_plain = plain.generate(ids, max_new_tokens=64, tau=0.9)
    out_p2 = p2_eng.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert out_p2[-1].item() == EOS
    assert p2_eng.stats.p2_attempts == 1
    assert p2_eng.stats.p2_hits == 1
    assert p2_eng.stats.passes == plain.stats.passes - 1
    if early_stop:
        # Block 0 took 2 denoise + 1 P2 commit_denoise, then stopped inside window 0 of block 1.
        assert p2_eng.stats.denoise == 2
        assert p2_eng.stats.commit == 1


@pytest.mark.parametrize("prompt_len", [20, 32, 64])
def test_p2_prompt_shapes_and_budget_boundary(prompt_len: int) -> None:
    fwd = _two_block_forward(t0_guess=888, t0_actual=888, w0_all_fast=False)
    ids = torch.arange(10, 10 + prompt_len, dtype=torch.long)
    plain = make_engine(fwd, capacity=256, p2=False)
    p2_eng = make_engine(fwd, capacity=256, p2=True)

    out_plain = plain.generate(ids, max_new_tokens=64, tau=0.9)
    out_p2 = p2_eng.generate(ids, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert p2_eng.stats.p2_attempts == 1
    assert p2_eng.stats.p2_hits == 1
    assert p2_eng.stats.passes == plain.stats.passes - 1


def test_p2_tight_capacity_falls_back_cleanly() -> None:
    fwd = _two_block_forward(t0_guess=777, t0_actual=EOS, w0_all_fast=True)
    # Prompt len 20 with capacity=32 fits block 0 ([0..32)) and stops on block 0's commit seed EOS.
    # Because cached + 2*BLOCK = 64 > 32, P2 must fall back to the 32-row commit pass.
    ids20 = torch.arange(10, 30, dtype=torch.long)
    plain = make_engine(fwd, capacity=32, p2=False)
    p2_eng = make_engine(fwd, capacity=32, p2=True)

    out_plain = plain.generate(ids20, max_new_tokens=64, tau=0.9)
    out_p2 = p2_eng.generate(ids20, max_new_tokens=64, tau=0.9)

    assert torch.equal(out_p2, out_plain)
    assert out_p2[-1].item() == EOS
    assert p2_eng.stats.p2_attempts == 0
    assert p2_eng.stats.passes == plain.stats.passes


def test_p2_midrun_capacity_fallback_and_skip_head() -> None:
    """When cached + 2*BLOCK exceeds capacity mid-run, P2 falls back cleanly; prefill skips head when unaligned."""
    calls: list = []
    state: dict = {}
    fwd = _two_block_forward(
        t0_guess=888, t0_actual=888, w0_all_fast=True, calls=calls, state=state
    )
    # Prompt len 40 -> prefill [0..32) (unaligned -> skip_head=True), block 0 at [32..64).
    # capacity=96 fits block 0 and P2? 32 + 64 == 96 -> P2 fits! capacity=80 < 96 -> falls back cleanly
    # if block 1 only needs 32? Wait: 64 + 32 = 96 fits at capacity=96! Wait: at capacity=96, block 0
    # runs at cached=32 -> 32 + 64 == 96 -> DOES run P2; at capacity=95 or 96 with prompt len 70:
    # prompt len 70 -> cached=64, 64 + 64 = 128 > capacity=96 -> P2 skipped at block 0, block 0 commits to 96!
    ids40 = torch.arange(10, 50, dtype=torch.long)
    p2_fit = make_engine(fwd, capacity=96, p2=True)
    state["net"] = p2_fit.net
    out_fit = p2_fit.generate(ids40, max_new_tokens=64, tau=0.9)
    assert any(c["m"] == 32 and c["skip_head"] and c["stock_attention"] for c in calls)
    assert p2_fit.stats.p2_attempts == 1 and p2_fit.stats.p2_hits == 1

    # Tight mid-run capacity=96 with prompt len 70 (cached=64): 64+64=128 > 96, so P2 skips cleanly.
    # Use _two_block_forward where seed at commit is EOS or 1 block ends at 96:
    calls.clear()
    plain96 = make_engine(fwd, capacity=128, p2=False)
    p2_fallback = make_engine(fwd, capacity=96, p2=True)
    ids60 = torch.arange(10, 70, dtype=torch.long)  # cached=32 -> Wait: 32 < 64, 64..96 is block 1!
    # With max_new_tokens=64 and capacity=96: block 0 starts cached=32 (uses [32..64)), P2 needs [32..96) <= 96!
    # To force mid-run P2 fallback at block 0 while finishing in 2 blocks, set eos_in_next_w0 on 70-token prompt at capacity=96?
    # Wait: prompt 70 -> block 0 cached=64 -> [64..96) fits 96; P2 needs 128 > 96 -> falls back cleanly!
    # Stop on block 0 commit seed EOS using _two_block_forward(t0_actual=EOS):
    fwd_stop = _two_block_forward(t0_guess=888, t0_actual=EOS, w0_all_fast=True, calls=calls, state=state)
    plain_stop = make_engine(fwd_stop, capacity=96, p2=False)
    p2_stop = make_engine(fwd_stop, capacity=96, p2=True)
    ids70 = torch.arange(10, 80, dtype=torch.long)
    state["net"] = plain_stop.net
    expected_stop = plain_stop.generate(ids70, max_new_tokens=64, tau=0.9)
    calls.clear()
    state["net"] = p2_stop.net
    got_stop = p2_stop.generate(ids70, max_new_tokens=64, tau=0.9)
    assert torch.equal(got_stop, expected_stop)
    assert p2_stop.stats.p2_attempts == 0
    assert out_fit[:40].tolist() == ids40.tolist()


def test_engine_input_and_upfront_capacity_checks() -> None:
    """E1 & E2: validate shapes, max_new_tokens=0 in AR, and impossible capacities before _prefill."""
    called = 0

    def counting_fwd(ids, length, last_only=False, packed=True, **kwargs):
        nonlocal called
        called += 1
        return make_logits(len(ids))

    # AR validation & max_new_tokens == 0
    ar = make_engine(counting_fwd, mode="ar", capacity=16)
    ids = torch.arange(5, 13, dtype=torch.long)
    with pytest.raises(ValueError, match="1-D"):
        ar.ar_generate(ids[None], max_new_tokens=4)
    with pytest.raises(ValueError, match="1-D"):
        ar.ar_generate(torch.empty(0, dtype=torch.long), max_new_tokens=4)
    out0 = ar.ar_generate(ids, max_new_tokens=0)
    assert torch.equal(out0, ids) and out0 is not ids
    assert ar.stats.prompt_tokens == len(ids) and ar.stats.gen_tokens == 0 and called == 0

    # AR capacity overflow checks before _prefill
    with pytest.raises(ValueError, match="capacity"):
        ar.ar_generate(torch.arange(17, dtype=torch.long), max_new_tokens=4)
    with pytest.raises(ValueError, match="capacity"):
        ar.ar_generate(torch.arange(16, dtype=torch.long), max_new_tokens=4)
    assert called == 0

    # dLLM upfront capacity check before _prefill
    dllm = make_engine(counting_fwd, mode="dllm", capacity=32)
    with pytest.raises(ValueError, match="capacity"):
        dllm.generate(torch.arange(40, dtype=torch.long), max_new_tokens=32)
    with pytest.raises(ValueError, match="capacity"):
        make_engine(counting_fwd, mode="dllm", capacity=64).generate(
            torch.arange(65, dtype=torch.long), max_new_tokens=0
        )
    assert called == 0


def test_prepare_accepts_iterable_tau_and_binds_closures() -> None:
    """E5: prepare() pre-captures every requested tau without closure aliasing."""
    eng = make_engine(lambda *a, **k: make_logits(1), mode="dllm", capacity=64, p2=True)
    eng.graphs = True
    recorded: list[tuple] = []

    def fake_graph(key, body):
        recorded.append((key, body))
        return None, None

    eng._graph = fake_graph
    eng.prepare(total=64, tau=[0.9, 0.7])
    denoise_calls = [(k, body) for k, body in recorded if k[0] == "denoise"]
    p2_calls = [(k, body) for k, body in recorded if k[0] == "p2"]
    assert {k[2] for k, _ in denoise_calls} == {0.9, 0.7}
    assert {k[2] for k, _ in p2_calls} == {0.9, 0.7}
    # Check each captured body closure binds its own distinct tau.
    seen_taus = []
    eng._denoise = lambda length, tau: seen_taus.append(tau) or torch.zeros(4, dtype=torch.int32)
    for _, body in denoise_calls:
        body()
    assert set(seen_taus) == {0.9, 0.7}


def test_plot_p1_p2_p3_renders_png(tmp_path) -> None:
    import json
    from pathlib import Path
    from bench.plot_p1_p2_p3 import plot_p1_p2_p3

    p1_p2_dir = tmp_path / "g3_p1_p2"
    p1_p2_dir.mkdir()
    for idx, (tag, passes, ms_tot, att, hits) in enumerate(
        [
            ("g3_tau09_finish_block", 100, 1500.0, 0, 0),
            ("g3_tau09_p1", 90, 1350.0, 0, 0),
            ("g3_tau09_p1_p2", 84, 1270.0, 6, 6),
            ("g3_tau07_p1", 75, 1120.0, 0, 0),
            ("g3_tau07_p1_p2", 69, 1030.0, 7, 6),
        ]
    ):
        rid = f"run{idx:04d}"
        (p1_p2_dir / f"{rid}.meta.json").write_text(
            json.dumps({"tag": tag, "captures": 3 if att else 2, "gpu": "Test GPU"})
        )
        (p1_p2_dir / f"{rid}.jsonl").write_text(
            json.dumps(
                {
                    "ms_total": ms_tot,
                    "passes": passes,
                    "gen_tokens": 180,
                    "p2_attempts": att,
                    "p2_hits": hits,
                }
            )
            + "\n"
        )

    prof_dir = tmp_path / "profile_p2"
    prof_dir.mkdir()
    for L, ms32, ms64 in [(128, 14.3, 14.9), (512, 14.9, 16.4), (2048, 17.8, 22.1)]:
        for p2, ms in [(False, ms32), (True, ms64)]:
            rid = f"p_{L}_{int(p2)}"
            (prof_dir / f"{rid}.meta.json").write_text(json.dumps({"L": L, "p2": p2}))
            (prof_dir / f"{rid}.jsonl").write_text(
                json.dumps(
                    {
                        "ms_median": ms,
                        "by_category_ms": {"attention": 1.0 if p2 else 0.6},
                    }
                )
                + "\n"
            )

    out_png = tmp_path / "out.png"
    res = plot_p1_p2_p3(
        p1_p2_dir=p1_p2_dir,
        profile_dir=prof_dir,
        hit_rates_dir=Path("results/hit_rates"),
        out=out_png,
    )
    assert res == out_png and out_png.exists() and out_png.stat().st_size > 1024
