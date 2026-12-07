"""Driver parity: the static-cache, graph-captured engine against the reference decoders.

Run after switching ops to your CUDA backend, e.g.
    DLLM_OURS=silu_mul,add_rmsnorm uv run pytest -q -rs tests/test_engine.py
DLLM_OURS takes a comma-separated op list, or "all".
"""

import contextlib
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from dllm import ops
from dllm.config import BLOCK, EOS, MASK
from dllm.engine import Engine
from dllm.engine.single_pass import SinglePass
from dllm.prompts import gsm8k_prompt_ids
from dllm.reference_decode import decode

FIVE_OPS = [
    "add_rmsnorm",
    "rope_kv_write",
    "block_attention",
    "silu_mul",
    "select_commit",
]

QUESTIONS = [
    json.loads(line)["question"]
    for line in Path("eval/gsm8k_100.jsonl").read_text().splitlines()[:2]
]
# Cover every prefill branch of INTERFACES.md §3.6: no prefill (N < 32), the exactly-32
# quirk, a prefill whose last row seeds the first block (N = 64) and two real prompts.
PROMPTS = ["gsm0", "gsm1", "short20", "exact32", "aligned64"]


@pytest.fixture(scope="module", autouse=True)
def backends():
    chosen = os.environ.get("DLLM_OURS", "")
    names = list(ops.available()) if chosen == "all" else chosen.split(",")
    saved = ops.available()
    for name in filter(None, names):
        ops.set_backend(name, "ours")
    yield
    for name, backend in saved.items():
        ops.set_backend(name, backend)


def prompt(tok, name: str, device) -> torch.Tensor:
    ids = [gsm8k_prompt_ids(tok, q, device) for q in QUESTIONS]
    sizes = {"short20": 20, "exact32": 32, "aligned64": 64}
    return ids[int(name[-1])] if name.startswith("gsm") else ids[0][: sizes[name]]


@pytest.fixture(scope="module")
def dllm_engine(checkpoint):
    model, tok = checkpoint
    engine = Engine(model, "dllm", capacity=1024)
    try:
        yield model, tok, engine
    finally:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@pytest.mark.slow
@pytest.mark.parametrize("tau", [1.0, 0.9, 0.7])
@pytest.mark.parametrize("name", PROMPTS)
def test_dllm_parity(dllm_engine, name: str, tau: float) -> None:
    model, tok, engine = dllm_engine
    ids = prompt(tok, name, model.device)
    passes = 0

    def count(*_):
        nonlocal passes
        passes += 1

    expected = decode(model, ids, 128, tau, observe=count)
    got = engine.generate(ids, 128, tau)
    assert torch.equal(got, expected), f"{name} tau={tau}: tokens differ"
    assert engine.stats.passes == passes
    assert engine.stats.gen_tokens == len(expected) - len(ids)


@pytest.mark.slow
@pytest.mark.parametrize("checkpoint", ["ar"], indirect=True)
def test_ar_parity(checkpoint) -> None:
    """Greedy tokens equal HF generate, up to a one-ulp tie in HF's own logits.

    HF's cached M=1 step runs unmasked SDPA over the exact length; the stock
    block_attention op runs masked SDPA, a different kernel. Where HF's top two logits
    are one bf16 step apart, the two can pick different tokens (HF's own full
    recompute and cached decode disagree there too). Any other difference fails.
    """
    model, tok = checkpoint
    engine = Engine(model, "ar", capacity=1024)
    for question in QUESTIONS + ["What is two plus three?"]:
        ids = gsm8k_prompt_ids(tok, question, model.device)
        expected = model.generate(
            ids[None],
            attention_mask=torch.ones_like(ids[None]),
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.0,
        )[0]
        got = engine.ar_generate(ids, 128)
        if torch.equal(got, expected):
            assert engine.stats.gen_tokens == len(expected) - len(ids)
            continue
        n = min(len(got), len(expected))
        diff = (got[:n] != expected[:n]).nonzero()
        assert len(diff), "one output is a prefix of the other"
        at = int(diff[0, 0])
        with torch.inference_mode():
            logits = model(expected[:at][None]).logits[0, -1]
        top = logits.max()
        ulp = 2.0 ** (torch.floor(torch.log2(top.float().abs())) - 7)
        for token in (got[at], expected[at]):
            assert top - logits[token] <= ulp, f"not a near-tie at {at}: {question!r}"
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def backends_set(names: list[str]):
    """Switch the named ops to the CUDA backend, restoring the previous backends after."""
    saved = ops.available()
    for name in names:
        ops.set_backend(name, "ours")
    try:
        yield
    finally:
        for name, backend in saved.items():
            ops.set_backend(name, backend)


def graph_and_eager(model, mode: str, run, **kwargs) -> tuple:
    """Run the same generation on a graph engine and an eager one sequentially to fit 8 GB VRAM."""
    graph = Engine(model, mode, capacity=1024, **kwargs)
    got_graph = run(graph)
    graph_info = SimpleNamespace(effective_bucket=graph.effective_bucket, stats=graph.stats)
    del graph
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eager = Engine(model, mode, capacity=1024, graphs=False, **kwargs)
    got_eager = run(eager)
    eager_info = SimpleNamespace(stats=eager.stats)
    del eager
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return graph_info, got_graph, eager_info, got_eager


@pytest.mark.slow
def test_k2_drops_buckets_and_graph_matches_eager(checkpoint) -> None:
    """With K2 on there is one graph per pass kind however far the cache grows."""
    model, tok = checkpoint
    ids = prompt(tok, "gsm0", model.device)
    with backends_set(["block_attention"]):
        graph, got_graph, eager, got_eager = graph_and_eager(
            model, "dllm", lambda e: e.generate(ids, 256, 0.9)
        )
        assert graph.effective_bucket == 1024
        assert graph.stats.captures == 2  # one denoise graph and one commit graph
    assert torch.equal(got_graph, got_eager)
    assert graph.stats.passes == eager.stats.passes


@pytest.mark.slow
@pytest.mark.parametrize("checkpoint", ["ar"], indirect=True)
def test_k2_ar_drops_buckets_and_graph_matches_eager(checkpoint) -> None:
    model, tok = checkpoint
    ids = gsm8k_prompt_ids(tok, QUESTIONS[0], model.device)
    with backends_set(["block_attention"]):
        graph, got_graph, eager, got_eager = graph_and_eager(
            model, "ar", lambda e: e.ar_generate(ids, 128)
        )
        assert graph.effective_bucket == 1024
        assert graph.stats.captures == 1
    assert torch.equal(got_graph, got_eager)


@pytest.mark.slow
def test_all_five_ops_graph_matches_eager(checkpoint) -> None:
    model, tok = checkpoint
    ids = prompt(tok, "gsm0", model.device)
    five = ["add_rmsnorm", "rope_kv_write", "block_attention", "silu_mul", "select_commit"]
    with backends_set(five):
        graph, got_graph, eager, got_eager = graph_and_eager(
            model, "dllm", lambda e: e.generate(ids, 128, 0.9), packed_qkv=True
        )
        assert graph.stats.captures == 2
    assert torch.equal(got_graph, got_eager)
    assert graph.stats.passes == eager.stats.passes


@pytest.mark.slow
def test_packed_qkv_single_pass_and_graph_parity(checkpoint) -> None:
    model, tok = checkpoint
    ids = prompt(tok, "gsm0", model.device)
    graph, got_graph, eager, got_eager = graph_and_eager(
        model, "dllm", lambda e: e.generate(ids, 128, 0.9), packed_qkv=True
    )
    assert torch.equal(got_graph, got_eager)
    assert graph.stats.passes == eager.stats.passes

    net = SinglePass(model, capacity=64, block_size=BLOCK, packed_qkv=True)
    try:
        with torch.inference_mode():
            block = ids[:BLOCK]
            base = model.model
            layer0 = base.layers[0]
            emb = base.embed_tokens(block)
            norm = (
                emb.float()
                * torch.rsqrt(
                    emb.float().square().mean(-1, keepdim=True)
                    + model.config.rms_norm_eps
                )
            ).to(emb.dtype) * layer0.input_layernorm.weight
            w_qkv, b_qkv = net.qkv[0]
            q_p, k_p, v_p = [
                t.view(BLOCK, -1, 128)
                for t in F.linear(norm, w_qkv, b_qkv).split(net.qkv_sizes[0], dim=-1)
            ]
            attn = layer0.self_attn
            for packed_t, proj in (
                (q_p, attn.q_proj),
                (k_p, attn.k_proj),
                (v_p, attn.v_proj),
            ):
                assert packed_t.stride() == (2048, 128, 1)
                bias = proj.bias.float() if proj.bias is not None else None
                oracle = F.linear(norm.float(), proj.weight.float(), bias).reshape(
                    BLOCK, -1, 128
                )
                ref_bf16 = oracle.bfloat16()
                below = torch.nextafter(ref_bf16, torch.full_like(ref_bf16, -torch.inf))
                above = torch.nextafter(ref_bf16, torch.full_like(ref_bf16, torch.inf))
                assert ((packed_t >= below) & (packed_t <= above)).float().mean() >= 0.999
                sep_t = proj(norm).reshape(BLOCK, -1, 128)
                assert (packed_t.float() - oracle).abs().max() <= (
                    sep_t.float() - oracle
                ).abs().max() + 1e-3

            net.start.fill_(0)
            separate = net.forward(block, 64, stock_attention=True)
            net.start.fill_(0)
            packed = net.forward(block, 64, stock_attention=True, packed_qkv=True)
            assert (
                F.cosine_similarity(separate.float(), packed.float(), dim=-1).min()
                >= 0.999
            )
    finally:
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _free(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.slow
@pytest.mark.parametrize("name", ["gsm0", "short20"])
def test_p1_matches_finish_block(checkpoint, name: str) -> None:
    model, tok = checkpoint
    ids = prompt(tok, name, model.device)
    with backends_set(FIVE_OPS):
        eng_p1 = Engine(
            model, "dllm", capacity=1024, packed_qkv=True, early_stop=True
        )
        out_p1 = eng_p1.generate(ids, 256, 0.9)
        p1_stats = eng_p1.stats
        _free(eng_p1)

        eng_finish = Engine(
            model, "dllm", capacity=1024, packed_qkv=True, early_stop=False
        )
        out_finish = eng_finish.generate(ids, 256, 0.9)
        finish_stats = eng_finish.stats
        _free(eng_finish)

    assert torch.equal(out_p1, out_finish)
    if EOS in out_p1[len(ids) :].tolist():
        assert p1_stats.passes <= finish_stats.passes
        assert p1_stats.commit <= finish_stats.commit
    if name == "gsm0":
        # gsm0 reaches EOS mid-block at token 171, so P1 saves both denoise and commit passes.
        assert p1_stats.passes < finish_stats.passes
        assert p1_stats.commit < finish_stats.commit


@pytest.mark.slow
@pytest.mark.parametrize("use_five", [False, True])
def test_p2_step_equivalence_hit_and_miss(checkpoint, use_five: bool) -> None:
    """Fused P2 hit matches M=32 commit+denoise semantics; wrong guess leaves block b bitwise equal."""
    model, tok = checkpoint
    ids = prompt(tok, "gsm0", model.device)
    ctx = backends_set(FIVE_OPS) if use_five else contextlib.nullcontext()
    vocab = model.model.embed_tokens.weight.shape[0]
    with ctx, torch.inference_mode():
        eng = Engine(
            model,
            "dllm",
            capacity=1024,
            graphs=False,
            packed_qkv=use_five,
            p2=True,
        )
        try:
            n = len(ids)
            cached = n // BLOCK * BLOCK
            eng._prefill(ids[:cached])
            first, size = cached, cached + BLOCK
            block = ids.new_full((BLOCK,), MASK)
            block[: n - first] = ids[first:n]
            eng.ids.copy_(block)
            eng.gen_start.fill_(n - first)
            eng.net.start.fill_(cached)
            len1 = eng._length(cached, BLOCK)
            for w in range(4):
                eng.window.copy_(eng.windows[w])
                while True:
                    _, done, _, _ = eng._run(
                        ("denoise", len1, 0.9), lambda: eng._denoise(len1, 0.9)
                    )
                    if done:
                        break

            # Save post-block-0 denoise state right before committing block 0.
            saved_ids = eng.ids.clone()
            saved_k = eng.net.k[:, :, : cached + 2 * BLOCK].clone()
            saved_v = eng.net.v[:, :, : cached + 2 * BLOCK].clone()
            len2 = eng._length(cached, 2 * BLOCK)

            # 1) Plain M=32 commit -> get true t0_actual and committed K/V for block 0.
            eng._commit(len1)
            t0_actual = eng.seed.clone()
            k_commit = eng.net.k[:, :, cached : cached + BLOCK].clone()
            v_commit = eng.net.v[:, :, cached : cached + BLOCK].clone()
            logits32 = eng.net.forward(saved_ids, len1, packed_qkv=use_five)
            assert torch.equal(logits32[-1].argmax().view(1), t0_actual)

            # Sequential next-block window-0 logits & selection for M=32 baseline comparison.
            next_block32 = ids.new_full((BLOCK,), MASK)
            next_block32[0] = t0_actual[0]
            eng.net.start.fill_(cached + BLOCK)
            next_logits32 = eng.net.forward(next_block32, len2, packed_qkv=use_five)

            # Restore state cleanly before P2 hit run.
            def restore() -> None:
                eng.ids.copy_(saved_ids)
                eng.net.start.fill_(cached)
                eng.net.k[:, :, : cached + 2 * BLOCK].copy_(saved_k)
                eng.net.v[:, :, : cached + 2 * BLOCK].copy_(saved_v)

            restore()
            ids64_in = torch.cat((saved_ids, next_block32))
            logits64 = eng.net.forward(
                ids64_in, len2, packed=eng.p2_packed, packed_qkv=use_five
            )
            l0_cos = F.cosine_similarity(
                logits64[:BLOCK].float(), logits32.float(), dim=-1
            )
            l1_cos = F.cosine_similarity(
                logits64[BLOCK:].float(), next_logits32.float(), dim=-1
            )
            assert l0_cos.mean() >= 0.999 and l0_cos.min() >= 0.995
            assert l1_cos.mean() >= 0.999 and l1_cos.min() >= 0.995

            # 2) P2 hit (guess == t0_actual): verify seed, K/V match, and next-block window-0 selection.
            restore()
            eng.guess.copy_(t0_actual)
            out_hit = eng._commit_denoise(len2, 0.9)
            assert int(out_hit[5]) == 1
            assert torch.equal(eng.seed, t0_actual)
            expected_w0 = ops.select_commit(
                next_logits32, next_block32, eng.windows[0], 0.9, MASK
            )
            assert int(out_hit[0]) >= 1
            assert torch.equal(out_hit[:3].int(), expected_w0[:3].int())
            assert torch.equal(eng.ids64[BLOCK:], next_block32)
            k_hit = eng.net.k[:, :, cached : cached + BLOCK].clone()
            v_hit = eng.net.v[:, :, cached : cached + BLOCK].clone()
            k_cos = F.cosine_similarity(k_hit.float(), k_commit.float(), dim=-1)
            v_cos = F.cosine_similarity(v_hit.float(), v_commit.float(), dim=-1)
            assert k_cos.mean() >= 0.9995 and k_cos.min() >= 0.99
            assert v_cos.mean() >= 0.9995 and v_cos.min() >= 0.99

            # 3) P2 miss isolation: wrong guess leaves block 0 K/V & t0_actual bitwise identical!
            restore()
            eng.guess.copy_((t0_actual + 1) % vocab)
            out_miss = eng._commit_denoise(len2, 0.9)
            assert int(out_miss[5]) == 0
            assert torch.equal(eng.seed, t0_actual)
            assert torch.equal(eng.net.k[:, :, cached : cached + BLOCK], k_hit)
            assert torch.equal(eng.net.v[:, :, cached : cached + BLOCK], v_hit)
        finally:
            _free(eng)


@pytest.mark.slow
@pytest.mark.parametrize("use_five", [False, True])
def test_p2_graph_matches_eager_and_saves_passes(checkpoint, use_five: bool) -> None:
    model, tok = checkpoint
    ids = prompt(tok, "gsm0", model.device)
    ctx = backends_set(FIVE_OPS) if use_five else contextlib.nullcontext()
    with ctx:
        graph, got_graph, eager, got_eager = graph_and_eager(
            model,
            "dllm",
            lambda e: e.generate(ids, 128, 0.9),
            packed_qkv=use_five,
            p2=True,
        )
        assert torch.equal(got_graph, got_eager)
        assert graph.stats.passes == eager.stats.passes
        assert graph.stats.p2_attempts == eager.stats.p2_attempts
        assert graph.stats.p2_hits == eager.stats.p2_hits
        assert graph.stats.p2_hits > 0
        if use_five:
            assert graph.stats.captures == 3  # denoise + p2 + final-block commit

        plain = Engine(model, "dllm", capacity=1024, packed_qkv=use_five, p2=False)
        plain.generate(ids, 128, 0.9)
        plain_passes = plain.stats.passes
        _free(plain)
        assert graph.stats.passes < plain_passes


@pytest.mark.slow
def test_p2_stock_parity(checkpoint) -> None:
    """Stock P2 matches decode bitwise on 4/5 parity prompts and diverges on gsm1 (M=64 rounding)."""
    model, tok = checkpoint
    for name in ("short20", "exact32", "aligned64", "gsm0", "gsm1"):
        ids = prompt(tok, name, model.device)
        expected = decode(model, ids, 128, 0.9)
        eng_p2 = Engine(model, "dllm", capacity=1024, p2=True)
        got = eng_p2.generate(ids, 128, 0.9)
        stats = eng_p2.stats
        _free(eng_p2)
        assert stats.p2_attempts > 0
        if name in ("gsm0", "short20", "gsm1"):
            assert stats.p2_hits > 0
        if name == "gsm1":
            assert not torch.equal(got, expected)
            assert len(got) >= len(ids)
            if got[-1].item() == EOS:
                assert EOS not in got[len(ids) : -1].tolist()
            assert len(got) <= len(expected) + BLOCK
        else:
            assert torch.equal(got, expected)


@pytest.mark.slow
@pytest.mark.parametrize("checkpoint", ["ar"], indirect=True)
def test_ar_all_ops_packed_qkv_graph_matches_eager(checkpoint) -> None:
    """Final AR engine mix (all 5 ops + packed QKV) captures one graph and matches eager."""
    model, tok = checkpoint
    ids = gsm8k_prompt_ids(tok, QUESTIONS[0], model.device)
    with backends_set(FIVE_OPS):
        graph, got_graph, eager, got_eager = graph_and_eager(
            model, "ar", lambda e: e.ar_generate(ids, 128), packed_qkv=True
        )
        assert graph.effective_bucket == 1024
        assert graph.stats.captures == 1
    assert torch.equal(got_graph, got_eager)
    assert graph.stats.passes == eager.stats.passes


@pytest.mark.slow
def test_five_ops_packed_p2_shipping_mix(checkpoint) -> None:
    """Shipping mix (FIVE_OPS + packed_qkv + P2) saves passes, keeps valid EOS, and matches eager."""
    model, tok = checkpoint
    with backends_set(FIVE_OPS):
        for name in ("gsm0", "short20"):
            ids = prompt(tok, name, model.device)
            ref = decode(model, ids, 128, 0.9)
            graph, got_graph, eager, got_eager = graph_and_eager(
                model,
                "dllm",
                lambda e, ids=ids: e.generate(ids, 128, 0.9),
                packed_qkv=True,
                p2=True,
            )
            assert torch.equal(got_graph, got_eager)
            assert graph.stats.captures == 3
            assert graph.stats.p2_hits > 0
            assert torch.equal(got_graph[: len(ids)], ids)
            if got_graph[-1].item() == EOS:
                assert EOS not in got_graph[len(ids) : -1].tolist()
            assert len(got_graph) <= len(ref) + BLOCK


@pytest.mark.slow
def test_prepare_multiple_taus_avoids_lazy_capture(checkpoint) -> None:
    """prepare(total, tau=[0.9, 0.7]) captures all graphs upfront without lazy recaptures."""
    model, tok = checkpoint
    ids = prompt(tok, "short20", model.device)
    with backends_set(FIVE_OPS):
        eng = Engine(model, "dllm", capacity=512, packed_qkv=True, p2=True)
        try:
            eng.prepare(len(ids) + 96, tau=[0.9, 0.7])
            before = eng.stats.captures
            assert before == 5  # denoise(0.9,0.7) + commit + p2(0.9,0.7)
            eng.generate(ids, 64, 0.9)
            assert eng.stats.captures == before
            eng.generate(ids, 64, 0.7)
            assert eng.stats.captures == before
        finally:
            _free(eng)
