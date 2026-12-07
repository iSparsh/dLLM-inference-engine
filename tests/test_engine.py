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
from dllm.config import BLOCK
from dllm.engine import Engine
from dllm.engine.single_pass import SinglePass
from dllm.prompts import gsm8k_prompt_ids
from dllm.reference_decode import decode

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
