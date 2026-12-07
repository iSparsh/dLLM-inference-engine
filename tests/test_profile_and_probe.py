"""CPU tests for tools/profile_engine.py and tools/check_step_parity.py.

Trace parsing, kernel categories, argument handling and the pass recorder run without a GPU.
The GPU paths of both tools are checked by running them on NVIDIA hardware.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


profile_engine = load_tool("profile_engine")
check_step_parity = load_tool("check_step_parity")


# --- kernel categories ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("block_attention_v2(__nv_bfloat16 const*, ...)", "attention"),
        ("k2_combine(float const*, float const*, ...)", "attention"),
        ("void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 64>>", "attention"),
        ("fmha_cutlassF_bf16_aligned_64x64_rf_sm80(AttentionKernel::Params)", "attention"),
        ("void at::native::sdpa_kernel", "attention"),
        ("rope_kv_write_kernel(__nv_bfloat16*, ...)", "rope_kv"),
        ("void at::native::index_copy_kernel<float>", "rope_kv"),
        ("rms_vec(__nv_bfloat16 const*, ...)", "rmsnorm"),
        ("rms_kernel(__nv_bfloat16 const*, ...)", "rmsnorm"),
        ("void at::native::vectorized_elementwise_kernel<4, rsqrt_kernel_cuda>", "rmsnorm"),
        ("silu_vec(__nv_bfloat16 const*, ...)", "silu_mul"),
        ("silu_mul_kernel(__nv_bfloat16 const*, ...)", "silu_mul"),
        ("partial_kernel(__nv_bfloat16 const*, ...)", "selection_eos"),
        ("merge_kernel(float const*, float*)", "selection_eos"),
        ("candidate_kernel(...)", "selection_eos"),
        ("commit_kernel(float const*, int const*, long*, ...)", "selection_eos"),
        ("void cunn_SoftMaxForward<8, bfloat16, float, bfloat16>", "selection_eos"),
        ("void at::native::reduce_kernel<512, 1, ReduceOp<ArgMaxOps<float>>>", "selection_eos"),
        ("nvjet_tst_128x8_64x16_4x1_v_bz_splitK_TNT", "gemm_cublas"),
        ("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn", "gemm_cublas"),
        ("void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm>", "gemm_cublas"),
        ("cublasLt::splitKreduce_kernel<32, 16, int, float>", "gemm_cublas"),
        ("void gemv2T_kernel_val<int, int, __nv_bfloat16>", "gemm_cublas"),
        ("void at::native::CatArrayBatchedCopy<bfloat16, unsigned int, 3, 128, 1>", "other"),
        ("void at::native::elementwise_kernel<128, 2, direct_copy_kernel_cuda>", "other"),
        ("void at::native::reduce_kernel<512, 1, ReduceOp<float, MeanOps<float>>>", "rmsnorm"),
        ("Memset (Device)", "other"),
    ],
)
def test_categorize_kernel(name: str, category: str) -> None:
    assert profile_engine.categorize_kernel(name) == category


def test_categories_cover_all_seven() -> None:
    names = {
        "block_attention_v1": "attention",
        "rope_kv_write_kernel": "rope_kv",
        "rms_vec": "rmsnorm",
        "silu_vec": "silu_mul",
        "commit_kernel": "selection_eos",
        "nvjet_tst_256x8": "gemm_cublas",
        "fill_kernel": "other",
    }
    assert {profile_engine.categorize_kernel(n) for n in names} == set(names.values())
    assert len(set(names.values())) == 7


# --- union_ms -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spans", "expected_ms"),
    [
        ([], 0.0),
        ([(0.0, 10.0), (5.0, 20.0)], 0.020),  # overlap
        ([(0.0, 100.0), (10.0, 20.0)], 0.100),  # nested
        ([(0.0, 10.0), (20.0, 30.0)], 0.020),  # disjoint
        ([(20.0, 30.0), (0.0, 10.0), (8.0, 22.0)], 0.030),  # unsorted chain
    ],
)
def test_union_ms(spans: list, expected_ms: float) -> None:
    assert profile_engine.union_ms(spans) == pytest.approx(expected_ms)


# --- analyze_trace ------------------------------------------------------------------------


def event(name: str, cat: str, ts: float, dur: float) -> dict:
    return {"ph": "X", "name": name, "cat": cat, "ts": ts, "dur": dur, "pid": 0, "tid": 0}


GEMM = "nvjet_tst_128x8_64x16_4x1_v_bz_splitK_TNT"
ATTENTION = "block_attention_v2(__nv_bfloat16 const*, ...)"
NORM = "rms_vec(__nv_bfloat16 const*, ...)"


def write_trace(path: Path, extra: list[dict] = (), span: bool = True) -> Path:
    events = [
        event("ENGINE_PASS", "user_annotation", 1000, 1000),
        event("ENGINE_PASS", "user_annotation", 2000, 1000),
        # The same annotation on the GPU track must not be mistaken for the span.
        event("ENGINE_SPAN", "gpu_user_annotation", 100, 50),
        event("aten::mm", "cpu_op", 1050, 40),
        event(GEMM, "kernel", 1100, 300),
        event(ATTENTION, "kernel", 1500, 100),
        event(NORM, "kernel", 1700, 50),
        event(GEMM, "kernel", 2100, 300),
        event("Memcpy DtoD (Device -> Device)", "gpu_memcpy", 2500, 100),
        # Outside the span: before it, exactly at its end, and long after.
        event(GEMM, "kernel", 500, 9999),
        event(GEMM, "kernel", 3000, 100),
        event(GEMM, "kernel", 5000, 100),
        *extra,
    ]
    if span:
        events.append(event("ENGINE_SPAN", "user_annotation", 1000, 2000))
    path.write_text(json.dumps({"traceEvents": events}))
    return path


def test_analyze_trace(tmp_path: Path) -> None:
    summary = profile_engine.analyze_trace(write_trace(tmp_path / "trace.json"))

    assert summary["passes"] == 2
    assert summary["wall_ms_per_pass"] == pytest.approx(1.0)
    # Kernels 300 + 100 + 50 + 300 and a 100 us copy, no overlaps: 850 us over two passes.
    assert summary["gpu_busy_ms_per_pass"] == pytest.approx(0.425)
    assert summary["kernels_per_pass"] == pytest.approx(2.0)
    assert summary["by_category_ms"] == pytest.approx(
        {"gemm_cublas": 0.3, "attention": 0.05, "rmsnorm": 0.025}
    )
    assert list(summary["by_category_ms"]) == ["gemm_cublas", "attention", "rmsnorm"]
    top = summary["top_kernels"]
    assert [k["name"] for k in top] == [GEMM, ATTENTION, NORM]
    assert top[0]["category"] == "gemm_cublas"
    assert top[0]["ms_per_pass"] == pytest.approx(0.3)
    assert top[0]["calls_per_pass"] == pytest.approx(1.0)


def test_analyze_trace_counts_overlapping_gpu_work_once(tmp_path: Path) -> None:
    trace = write_trace(tmp_path / "trace.json", [event("side_kernel", "kernel", 1150, 100)])
    summary = profile_engine.analyze_trace(trace)
    # The side kernel lies inside the first GEMM (1100-1400), so busy time is unchanged
    # while the kernel count and the "other" category grow.
    assert summary["gpu_busy_ms_per_pass"] == pytest.approx(0.425)
    assert summary["kernels_per_pass"] == pytest.approx(2.5)
    assert summary["by_category_ms"]["other"] == pytest.approx(0.05)


def test_analyze_trace_without_span_uses_pass_extent(tmp_path: Path) -> None:
    summary = profile_engine.analyze_trace(write_trace(tmp_path / "trace.json", span=False))
    assert summary["passes"] == 2
    assert summary["wall_ms_per_pass"] == pytest.approx(1.0)
    assert summary["kernels_per_pass"] == pytest.approx(2.0)


def test_analyze_trace_with_span_and_no_pass_marks_counts_one_pass(tmp_path: Path) -> None:
    path = tmp_path / "trace.json"
    events = [
        event("ENGINE_SPAN", "user_annotation", 0, 1000),
        event(GEMM, "kernel", 100, 200),
    ]
    path.write_text(json.dumps({"traceEvents": events}))
    summary = profile_engine.analyze_trace(path)
    assert summary["passes"] == 1
    assert summary["gpu_busy_ms_per_pass"] == pytest.approx(0.2)


def test_analyze_trace_custom_names_and_missing_annotations(tmp_path: Path) -> None:
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": [event(GEMM, "kernel", 0, 10)]}))
    with pytest.raises(ValueError, match="ENGINE_SPAN"):
        profile_engine.analyze_trace(path)
    events = [event("MY_SPAN", "user_annotation", 0, 100), event(GEMM, "kernel", 10, 20)]
    path.write_text(json.dumps({"traceEvents": events}))
    assert profile_engine.analyze_trace(path, span_name="MY_SPAN")["kernels_per_pass"] == 1.0


def test_format_summary_lists_categories_and_median(tmp_path: Path) -> None:
    summary = profile_engine.analyze_trace(write_trace(tmp_path / "trace.json"))
    text = profile_engine.format_summary(summary, ms_median=12.345)
    assert "12.345" in text
    assert "gemm_cublas" in text and "attention" in text and "rmsnorm" in text
    assert GEMM in text


# --- command lines ------------------------------------------------------------------------

PARITY_ARGS = ["--ours", "add_rmsnorm"]


def run_main(monkeypatch: pytest.MonkeyPatch, module, arguments: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", [f"{module.__name__}.py", *arguments])
    module.main()


@pytest.mark.parametrize("name", ["profile_engine", "check_step_parity"])
def test_help_lists_flags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, name: str
) -> None:
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, sys.modules[name], ["--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    for flag in ["--model", "--ours", "--packed-qkv", "--capacity", "--tau", "--out-dir"]:
        assert flag in out
    extra = ["--L", "--bucket", "--profile-passes", "--timing-iters"]
    extra = extra if name == "profile_engine" else ["--prompt-index", "--max-new-tokens"]
    for flag in extra:
        assert flag in out


@pytest.mark.parametrize("name", ["profile_engine", "check_step_parity"])
def test_script_runs_from_the_command_line(name: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / f"{name}.py"), "--help"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("usage:")


@pytest.mark.parametrize(
    ("arguments", "err_pattern"),
    [
        (["--model", "gpt"], r"invalid choice"),
        (["--ours", "no_such_op"], r"--ours takes ops"),
        (["--L", "8"], r"--L must be between"),
        (["--L", "2000", "--capacity", "1024"], r"--L must be between"),
        (["--model", "ar", "--L", "0"], r"--L must be between"),
        (["--bucket", "0"], r"--bucket must be positive"),
        (["--profile-passes", "0"], r"--profile-passes must be at least 1"),
        (["--timing-iters", "5"], r"--timing-iters must be at least 20"),
        (["--tau", "high"], r"invalid float value"),
        (["--no-such-flag"], r"unrecognized arguments"),
        ([], r"CUDA device"),
    ],
)
def test_profile_engine_rejects_bad_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    arguments: list[str],
    err_pattern: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, profile_engine, arguments)
    assert stop.value.code == 2
    assert re.search(err_pattern, capsys.readouterr().err, re.I)


@pytest.mark.parametrize(
    ("arguments", "err_pattern"),
    [
        ([], r"--ours"),
        (["--ours", ""], r"must name at least one op"),
        (["--ours", "no_such_op"], r"--ours takes ops"),
        ([*PARITY_ARGS, "--model", "gpt"], r"invalid choice"),
        ([*PARITY_ARGS, "--tau", "1.5"], r"--tau"),
        ([*PARITY_ARGS, "--prompt-index", "-1"], r"--prompt-index"),
        ([*PARITY_ARGS, "--prompt-index", "1000"], r"--prompt-index"),
        ([*PARITY_ARGS, "--max-new-tokens", "8"], r"--max-new-tokens"),
        ([*PARITY_ARGS, "--model", "ar", "--max-new-tokens", "0"], r"--max-new-tokens"),
        ([*PARITY_ARGS, "--capacity", "8"], r"--capacity"),
        ([*PARITY_ARGS, "--bogus"], r"unrecognized arguments"),
        (PARITY_ARGS, r"CUDA device"),
        (["--ours", "all"], r"CUDA device"),
    ],
)
def test_check_step_parity_rejects_bad_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    arguments: list[str],
    err_pattern: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, check_step_parity, arguments)
    assert stop.value.code == 2
    assert re.search(err_pattern, capsys.readouterr().err, re.I)


def test_missing_cuda_is_the_reported_reason(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.chdir(ROOT)
    for module, arguments in [(profile_engine, []), (check_step_parity, PARITY_ARGS)]:
        with pytest.raises(SystemExit):
            run_main(monkeypatch, module, arguments)
        assert "CUDA" in capsys.readouterr().err


# --- small helpers ------------------------------------------------------------------------


def test_engine_kwargs_keeps_only_accepted_arguments() -> None:
    class Before:
        def __init__(self, model, mode="dllm", capacity=4096, bucket=256, graphs=True): ...

    class After(Before):
        def __init__(self, model, mode="dllm", capacity=4096, bucket=256, graphs=True,
                     packed_qkv=False): ...

    wanted = dict(mode="ar", capacity=512, bucket=None, packed_qkv=True, graphs=False)
    for helper in (profile_engine.engine_kwargs, check_step_parity.engine_kwargs):
        assert helper(Before, **wanted) == (
            dict(mode="ar", capacity=512, graphs=False),
            ["packed_qkv"],
        )
        assert helper(After, **wanted) == (
            dict(mode="ar", capacity=512, graphs=False, packed_qkv=True),
            [],
        )
        # Not asking for packed QKV is never a warning, whatever the Engine supports.
        assert helper(Before, packed_qkv=False)[1] == []


def test_tau_is_rounded_to_bf16() -> None:
    assert check_step_parity.tau_bf16(0.9) == 0.8984375
    assert check_step_parity.tau_bf16(1.0) == 1.0


def pass_record(kind: str = "denoise", q_start: int = 64, after: list[int] | None = None) -> dict:
    return dict(
        kind=kind, q_start=q_start, ids=[7, 7], window=[0, 8],
        ids_after=after or [7, 8], seed=None,
    )


def test_first_divergence() -> None:
    same = [pass_record(), pass_record(q_start=96)]
    assert check_step_parity.first_divergence(same, [dict(r) for r in same]) is None
    flipped = [pass_record(), pass_record(q_start=96, after=[7, 9])]
    assert check_step_parity.first_divergence(same, flipped) == 1
    commit = [dict(pass_record("commit"), seed=5)]
    assert check_step_parity.first_divergence(commit, [dict(commit[0], seed=6)]) == 0
    assert check_step_parity.first_divergence(same, same[:1]) == 1


class FakeEngine:
    """Just enough of Engine for the pass recorder: a driver loop around `_run`."""

    def __init__(self, passes: list[tuple[str, int]]) -> None:
        self.passes = passes
        self.net = SimpleNamespace(
            k=torch.ones(1, 1, 4, 2), v=torch.ones(1, 1, 4, 2), start=torch.zeros(1, dtype=torch.int32)
        )
        self.ids = torch.zeros(2, dtype=torch.long)
        self.window = torch.tensor([0, 8], dtype=torch.int32)
        self.seed = torch.zeros(1, dtype=torch.long)

    def _run(self, key, body):
        body()
        return [0, 0, 0, 0]

    def generate(self) -> torch.Tensor:
        for kind, q_start in self.passes:
            self.net.start.fill_(q_start)
            self._run((kind, 64), lambda: self.ids.add_(1))
            if kind == "commit":
                self.seed.fill_(q_start)
        return self.ids.clone()


def test_traced_run_records_every_pass_and_zeroes_the_cache() -> None:
    engine = FakeEngine([("denoise", 64), ("denoise", 64), ("commit", 64)])
    out, records, snapshot = check_step_parity.traced_run(engine, engine.generate)
    assert snapshot is None and out.tolist() == [3, 3]
    assert [r["kind"] for r in records] == ["denoise", "denoise", "commit"]
    assert [r["ids"] for r in records] == [[0, 0], [1, 1], [2, 2]]
    assert [r["ids_after"] for r in records] == [[1, 1], [2, 2], [3, 3]]
    assert records[2]["seed"] == 0 and records[0]["seed"] is None
    assert engine.net.k.sum() == 0 and engine.net.v.sum() == 0
    assert "_run" not in engine.__dict__


def test_traced_run_snapshots_and_stops() -> None:
    engine = FakeEngine([("denoise", 64), ("denoise", 96), ("commit", 96)])
    out, records, snapshot = check_step_parity.traced_run(
        engine, engine.generate, lambda i, kind: i == 1
    )
    assert out is None and len(records) == 1
    assert snapshot.kind == "denoise" and snapshot.q_start == 96 and snapshot.length == 64
    assert snapshot.ids.tolist() == [1, 1] and snapshot.window.tolist() == [0, 8]
    assert "_run" not in engine.__dict__
    # The snapshot owns copies: later changes to the engine do not alter it.
    engine.ids.fill_(9)
    assert snapshot.ids.tolist() == [1, 1]


def test_bf16_ulps_measures_distance_to_the_rounded_oracle() -> None:
    oracle = torch.tensor([1.0, -8.2189, 0.0])
    near = oracle.bfloat16()
    assert check_step_parity.bf16_ulps(near, oracle) == 0.0
    one_up = torch.nextafter(near, torch.full_like(near, torch.inf))
    assert check_step_parity.bf16_ulps(one_up, oracle) == pytest.approx(1.0)
    two_up = torch.nextafter(one_up, torch.full_like(one_up, torch.inf))
    assert check_step_parity.bf16_ulps(two_up, oracle) == pytest.approx(2.0)


def test_norm_metrics_counts_elements_within_one_ulp() -> None:
    expected = torch.ones(4, 8, dtype=torch.bfloat16)
    theirs = expected.clone()
    theirs[0, 0] = 1.5  # far outside one ulp
    theirs[0, 1] = torch.nextafter(expected[0, 1], torch.tensor(2.0, dtype=torch.bfloat16))
    residual = torch.zeros(4, 8, dtype=torch.bfloat16)
    row = check_step_parity.norm_metrics(theirs, expected, residual.clone(), residual, "layer0")
    assert row["within_1ulp"] == pytest.approx(31 / 32)
    assert row["residual_exact"] is True
    off = residual.clone()
    off[0, 0] = 1
    assert check_step_parity.norm_metrics(theirs, expected, off, residual, "x")["residual_exact"] is False


def test_describe_divergence_reports_the_flipped_slot() -> None:
    stock_rec = pass_record(after=[7, 8, 9])
    ours_rec = pass_record(after=[7, 8, 4])
    stock = dict(ids_after=[7, 8, 9], conf=[0.5, 0.5, 0.8984375], guess=[0, 0, 9])
    ours = dict(ids_after=[7, 8, 4], conf=[0.5, 0.5, 0.90234375], guess=[0, 0, 4])
    row = check_step_parity.describe_divergence(12, stock_rec, ours_rec, stock, ours, 0.9)
    assert row["first_diff_pass"] == 12 and row["kind"] == "denoise" and row["slot"] == 2
    assert (row["stock_token"], row["ours_token"]) == (9, 4)
    assert (row["stock_conf"], row["ours_conf"]) == (0.8984375, 0.90234375)
    assert row["tau_bf16"] == 0.8984375 and row["replay_reproduces"] is True
