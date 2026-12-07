"""Check outputs and mutations, skipping only an explicit unfinished kernel."""

import json
from pathlib import Path

import pytest
import torch

from dllm import golden, ops
from dllm.op_cases import random_case
from dllm.ops import reference


def run_ours(name: str, args: dict) -> torch.Tensor | None:
    ops.set_backend(name, "ours")
    try:
        return getattr(ops, name)(**args)
    except RuntimeError as exc:
        if f"not implemented yet: {name}" in str(exc):
            pytest.skip(f"{name} CUDA stub")
        raise
    finally:
        ops.set_backend(name, "torch")


def compare_ulp(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.dtype != torch.bfloat16:
        torch.testing.assert_close(a, b)
        return
    below = torch.nextafter(b, torch.full_like(b, -torch.inf))
    above = torch.nextafter(b, torch.full_like(b, torch.inf))
    assert ((a >= below) & (a <= above)).float().mean().item() >= 0.999


def compare(name: str, args: dict, expected: dict) -> None:
    actual = run_ours(name, args)
    if "out" in expected and expected["out"] is not None:
        assert actual.dtype == expected["out"].dtype
        assert actual.shape == expected["out"].shape
    if name == "block_attention":
        oracle = reference.block_attention(
            args["q"].float(),
            args["k_cache"].float(),
            args["v_cache"].float(),
            args["q_start"],
            args["block_size"],
        )
        error = (actual.float() - oracle).abs().max()
        assert error <= 0.02 and error <= (expected["out"].float() - oracle).abs().max()
    elif actual is not None:
        if name == "select_commit":
            assert torch.equal(actual, expected["out"])
        else:
            compare_ulp(actual, expected["out"])
    for key in golden.MUTATES.get(name, ()):
        if key == "q":
            compare_ulp(args[key], expected[key])
        elif key == "k_cache":
            start = int(args["q_start"])
            end = start + len(args["q"])
            assert torch.equal(args[key][:, :start], expected[key][:, :start])
            assert torch.equal(args[key][:, end:], expected[key][:, end:])
            compare_ulp(args[key][:, start:end], expected[key][:, start:end])
        else:
            assert torch.equal(args[key], expected[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("name", "m"),
    [
        (name, m)
        for name in ops.available()
        for m in ([32] if name == "select_commit" else [1, 32, 64])
    ],
)
def test_random(name: str, m: int) -> None:
    args = random_case(name, m, 96, 192, 1 if m == 1 else 32)
    # Non-dense outer strides are valid. Run each reference before trying the stub.
    for k, t in list(args.items()):
        if isinstance(t, torch.Tensor) and t.ndim >= 2:
            view = t.new_empty(t.shape[:-1] + (t.shape[-1] + 3,))[..., : t.shape[-1]]
            args[k] = view.copy_(t)
    work = dict(args)
    for key in golden.MUTATES.get(name, ()):
        work[key] = args[key].clone()
    out = getattr(reference, name)(**work)
    compare(name, args, {"out": out, **work})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case",
    sorted(Path("artifacts/golden").glob("*/meta.json")),
    ids=lambda p: f"{json.loads(p.read_text())['op']}-{p.parent.name}",
)
def test_golden(case: Path) -> None:
    meta, tensors = golden.load(case.parent)
    args = {
        **meta["scalars"],
        **{k: t.cuda() for k, t in tensors.items() if not k.startswith("expected_")},
    }
    expected = {
        k.removeprefix("expected_"): t.cuda()
        for k, t in tensors.items()
        if k.startswith("expected_")
    }
    compare(meta["op"], args, expected)


def test_select_commit_tie_cpu() -> None:
    logits = torch.full((32, 16), -100, dtype=torch.bfloat16)
    logits[:, :2] = torch.tensor([0.0, 0.001])
    tokens = torch.full((32,), 151665)
    stats = reference.select_commit(
        logits, tokens, torch.tensor([8, 16], dtype=torch.int32), 1.0, 151665
    )
    assert tokens[8] == 0 and stats.tolist() == [1, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_example_graph() -> None:
    args = random_case("example_axpy", 1, 0, 32, 1)
    run_ours("example_axpy", args)
    graph = torch.cuda.CUDAGraph()
    ops.set_backend("example_axpy", "ours")
    try:
        with torch.cuda.graph(graph):
            out = ops.example_axpy(**args)
        args["x"].fill_(3)
        graph.replay()
        torch.testing.assert_close(out, reference.example_axpy(**args))
    finally:
        ops.set_backend("example_axpy", "torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 32, 64])
@pytest.mark.parametrize("b", [1, 32])
@pytest.mark.parametrize("start", [0, 47, 128])
def test_block_attention_boundaries(m: int, b: int, start: int) -> None:
    args = random_case("block_attention", m, start, 192, b)
    compare("block_attention", args, {"out": reference.block_attention(**args)})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_add_rmsnorm_without_x() -> None:
    args = random_case("add_rmsnorm", 32, 0, 32, 32)
    args["x"] = None
    residual = args["residual"].clone()
    compare(
        "add_rmsnorm",
        args,
        {"out": reference.add_rmsnorm(**args), "residual": residual},
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("empty", [False, True])
def test_select_commit_rounded_tie(empty: bool) -> None:
    args = random_case("select_commit", 32, 0, 32, 32)
    args["logits"].fill_(-100)
    args["logits"][:, 0] = 0
    args["logits"][:, 1] = 0.001
    if empty:
        args["tokens"][8:16] = 42
    tokens = args["tokens"].clone()
    expected = reference.select_commit(**{**args, "tokens": tokens})
    compare("select_commit", args, {"out": expected, "tokens": tokens})

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_select_commit_cross_chunk_tie():
    args = random_case("select_commit", 32, 0, 32, 32)
    args["logits"].fill_(-100)
    args["logits"][:, 4095] = 0
    args["logits"][:, 4096] = 0.001
    tokens = args["tokens"].clone()
    expected = reference.select_commit(**{**args, "tokens": tokens})
    compare("select_commit", args, {"out": expected, "tokens": tokens})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_golden_present() -> None:
    cases = sorted(Path("artifacts/golden").glob("*/meta.json"))
    assert cases and all((c.parent / "tensors.safetensors").exists() for c in cases)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "window",
    [[0, 8], [24, 32], [8, 8], [0, 32], [8, 20], [28, 40]],
)
def test_select_commit_windows(window: list[int]) -> None:
    args = random_case("select_commit", 32, 0, 32, 32)
    args["logits"].fill_(-100)
    args["logits"][:, 7] = 10.0
    args["tokens"].fill_(151665)
    args["window"] = torch.tensor(window, dtype=torch.int32, device="cuda")
    clamped = [window[0], min(window[1], window[0] + 8, 32)]
    expected_tokens = args["tokens"].clone()
    expected = reference.select_commit(
        logits=args["logits"],
        tokens=expected_tokens,
        window=torch.tensor(clamped, dtype=torch.int32, device="cuda"),
        tau=args["tau"],
        mask_id=args["mask_id"],
    )
    compare("select_commit", args, {"out": expected, "tokens": expected_tokens})
    if window[0] == window[1]:
        assert expected.tolist()[:2] == [0, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_select_commit_bf16_threshold_boundary() -> None:
    args = random_case("select_commit", 32, 0, 32, 32)
    args["logits"].fill_(-100.0)
    args["logits"][:, 1] = 0.0
    args["logits"][7, 0] = 5.0      # slot 8: 0.9921875 > 0.8984375 (commit)
    args["logits"][8, 0] = 2.21875  # slot 9: 0.90234375 > 0.8984375 (commit)
    args["logits"][9:15, 0] = 2.171875  # slots 10..15: 0.8984375 == bf16(0.9) (skip)
    args["tokens"].fill_(42)
    args["tokens"][8:16] = 151665
    expected_tokens = args["tokens"].clone()
    expected = reference.select_commit(**{**args, "tokens": expected_tokens})
    assert expected.tolist() == [2, 0, 0]
    assert expected_tokens[8:11].tolist() == [0, 0, 151665]
    compare("select_commit", args, {"out": expected, "tokens": expected_tokens})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [96, 128])
@pytest.mark.parametrize("b", [1, 32])
def test_block_attention_prefill(m: int, b: int) -> None:
    args = random_case("block_attention", m, 0, 256, b)
    compare("block_attention", args, {"out": reference.block_attention(**args)})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("m", "start"), [(32, 112), (32, 128), (1, 128)])
def test_block_attention_oob_q_start_clamped(m: int, start: int) -> None:
    args = random_case("block_attention", m, 0, 128, 1 if m == 1 else 32)
    args["q_start"].fill_(start)
    out = run_ours("block_attention", args)
    torch.cuda.synchronize()
    assert out.shape == (m, 12, 128) and torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rope_kv_write_longer_cos_sin() -> None:
    args = random_case("rope_kv_write", 32, 32, 128, 32)
    args["cos"] = args["cos"][:256]
    args["sin"] = args["sin"][:256]
    k_ref = args["k_cache"].clone()
    v_ref = args["v_cache"].clone()
    q_ref = args["q"].clone()
    reference.rope_kv_write(
        q_ref, args["k"], args["v"], k_ref, v_ref, args["q_start"], args["cos"], args["sin"]
    )
    compare("rope_kv_write", args, {"q": q_ref, "k_cache": k_ref, "v_cache": v_ref})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rope_kv_write_oob_q_start_guarded() -> None:
    cap = 128
    args = random_case("rope_kv_write", 32, 0, cap, 32)
    args["cos"] = args["cos"][:cap]
    args["sin"] = args["sin"][:cap]
    args["q_start"].fill_(112)
    k_before = args["k_cache"].clone()
    v_before = args["v_cache"].clone()
    ref_args = {
        "q": args["q"][:16].clone(),
        "k": args["k"][:16].clone(),
        "v": args["v"][:16].clone(),
        "k_cache": k_before.clone(),
        "v_cache": v_before.clone(),
        "q_start": args["q_start"].clone(),
        "cos": args["cos"],
        "sin": args["sin"],
    }
    reference.rope_kv_write(**ref_args)
    run_ours("rope_kv_write", args)
    torch.cuda.synchronize()
    assert torch.equal(args["k_cache"][:, :112], k_before[:, :112])
    assert torch.equal(args["v_cache"][:, :112], v_before[:, :112])
    compare_ulp(args["k_cache"][:, 112:], ref_args["k_cache"][:, 112:])
    assert torch.equal(args["v_cache"][:, 112:], ref_args["v_cache"][:, 112:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rope_kv_write_negative_q_start_guarded() -> None:
    cap = 128
    args = random_case("rope_kv_write", 32, 0, cap, 32)
    args["cos"] = args["cos"][:cap]
    args["sin"] = args["sin"][:cap]
    args["q_start"].fill_(-4)
    k_before = args["k_cache"].clone()
    v_before = args["v_cache"].clone()
    ref_args = {
        "q": args["q"][4:].clone(),
        "k": args["k"][4:].clone(),
        "v": args["v"][4:].clone(),
        "k_cache": k_before.clone(),
        "v_cache": v_before.clone(),
        "q_start": torch.tensor([0], dtype=torch.int32, device="cuda"),
        "cos": args["cos"],
        "sin": args["sin"],
    }
    reference.rope_kv_write(**ref_args)
    run_ours("rope_kv_write", args)
    torch.cuda.synchronize()
    assert torch.equal(args["k_cache"][:, 28:], k_before[:, 28:])
    assert torch.equal(args["v_cache"][:, 28:], v_before[:, 28:])
    compare_ulp(args["k_cache"][:, :28], ref_args["k_cache"][:, :28])
    assert torch.equal(args["v_cache"][:, :28], ref_args["v_cache"][:, :28])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_op_negative_inputs() -> None:
    bad_m = random_case("block_attention", 1, 0, 128, 32)
    bad_m["q"] = bad_m["q"].expand(2, 12, 128).contiguous()
    with pytest.raises((RuntimeError, ValueError)):
        run_ours("block_attention", bad_m)

    bad_stride = random_case("add_rmsnorm", 32, 0, 32, 32)
    raw = torch.empty(32, 1536 * 2, dtype=torch.bfloat16, device="cuda")[:, ::2]
    bad_stride["x"] = raw.copy_(bad_stride["x"])
    with pytest.raises(RuntimeError):
        run_ours("add_rmsnorm", bad_stride)

    bad_dtype = random_case("silu_mul", 32, 0, 32, 32)
    bad_dtype["gate_up"] = bad_dtype["gate_up"].float()
    with pytest.raises(RuntimeError):
        run_ours("silu_mul", bad_dtype)


def test_c4_ptx_arch_and_graph_k2_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock
    from dllm.engine.driver import Engine

    cuda_py = (Path(__file__).resolve().parents[1] / "dllm/ops/cuda.py").read_text()
    assert '"8.6;8.9+PTX"' in cuda_py

    eng = object.__new__(Engine)
    eng.packed_qkv = True
    eng.p2 = True
    eng.p2_packed = True
    eng.captured = {}
    eng._capture = MagicMock(side_effect=lambda fn: (fn,))

    monkeypatch.setenv("DLLM_K2_VERSION", "3")
    monkeypatch.setenv("DLLM_K2_ROWS", "8")
    monkeypatch.setenv("DLLM_K2_CHUNK", "64")
    eng._graph(("denoise", 4096, 0.9), lambda: torch.empty(1))

    monkeypatch.setenv("DLLM_K2_VERSION", "2")
    eng._graph(("denoise", 4096, 0.9), lambda: torch.empty(1))
    assert len(eng.captured) == 2
