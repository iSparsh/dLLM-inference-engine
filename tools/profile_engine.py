"""Break down one graph-replayed engine pass by op category (G2 profiling tool).

Builds an Engine with the chosen op backends, fills the static KV cache to a chosen
context length L from a short real prompt, captures one denoise pass (dLLM, 32 query rows)
or AR step (1 row) as a CUDA Graph, and reports:

- the unprofiled CUDA-event median of one graph replay (dllm.timing.benchmark), the number
  to quote for latency; and
- a torch.profiler breakdown of a few replays: wall time and GPU-busy time per pass, kernels
  per pass, ms per pass by op category and the top kernels. Profiler overhead inflates the
  wall time, so compare GPU-busy time to the event median, not the wall time.

The block's tokens are real (non-mask) tokens, so replays commit nothing and every replay
does the same work. L counts every valid key including the pass's own query rows.

Example: uv run python tools/profile_engine.py --model dllm --ours all --L 512
Needs a CUDA GPU and cached checkpoints (tools/download_models.py). Results go to
results/profile_engine/ through dllm.results.ResultWriter.
"""

import argparse
import collections
import inspect
import json
import tempfile
from pathlib import Path

CATEGORY_NEEDLES = [
    ("attention", ["block_attention", "k2_combine", "flash", "fmha", "sdpa", "attention"]),
    ("rope_kv", ["rope_kv_write", "index_copy"]),
    ("rmsnorm", ["rms_vec", "rms_kernel", "rmsnorm", "norm", "rsqrt", "meanops"]),
    ("silu_mul", ["silu_vec", "silu_mul", "silu"]),
    (
        "selection_eos",
        [
            "partial_kernel",
            "merge_kernel",
            "candidate_kernel",
            "commit_kernel",
            "select_commit",
            "eos_ready",
            "softmax",
            "argmax",
            "max_kernel",
        ],
    ),
    ("gemm_cublas", ["gemm", "gemv", "cutlass", "cublas", "s168", "mma", "nvjet", "splitk"]),
]
GPU_EVENT_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
TEXT = (
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and "
    "bakes muffins for her friends every day with four. She sells the remainder at the "
    "farmers' market daily for $2 per fresh duck egg. "
)


def categorize_kernel(name: str) -> str:
    """Op category of a CUDA kernel name. Attention and our kernels come before GEMM,
    because cuBLAS split-K and CUTLASS names are generic and fmha is a CUTLASS kernel."""
    key = name.lower()
    for category, needles in CATEGORY_NEEDLES:
        if any(needle in key for needle in needles):
            return category
    return "other"


def union_ms(spans: list[tuple[float, float]]) -> float:
    """Milliseconds covered by (start_us, end_us) spans, counting overlaps once."""
    end = total = 0.0
    for a, b in sorted(spans):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total / 1000


def analyze_trace(
    trace_path: str | Path,
    span_name: str = "ENGINE_SPAN",
    pass_name: str = "ENGINE_PASS",
    top: int = 15,
) -> dict:
    """Per-pass numbers from a Chrome trace written by torch.profiler.

    Takes the window of the span_name annotation (or, without it, the extent of the
    pass_name annotations) and counts the GPU events that start inside it.
    """
    events = json.loads(Path(trace_path).read_text())["traceEvents"]

    def marks(name: str) -> list[dict]:
        found = [
            e
            for e in events
            if e.get("name") == name and e.get("cat") == "user_annotation" and "ts" in e
        ]
        return sorted(found, key=lambda e: e["ts"])

    span, pass_marks = marks(span_name), marks(pass_name)
    if span:
        t0, t1 = span[0]["ts"], span[0]["ts"] + span[0].get("dur", 0)
    elif pass_marks:
        t0 = min(e["ts"] for e in pass_marks)
        t1 = max(e["ts"] + e.get("dur", 0) for e in pass_marks)
    else:
        raise ValueError(f"No {span_name} or {pass_name} annotation in {trace_path}.")
    passes = max(1, len(pass_marks))
    gpu = [
        e
        for e in events
        if e.get("cat") in GPU_EVENT_CATEGORIES and "ts" in e and t0 <= e["ts"] < t1
    ]
    kernels = [e for e in gpu if e["cat"] == "kernel"]
    by_category: collections.Counter = collections.Counter()
    by_name: collections.Counter = collections.Counter()
    calls: collections.Counter = collections.Counter()
    for e in kernels:
        category = categorize_kernel(e["name"])
        by_category[category] += e.get("dur", 0)
        by_name[(category, e["name"])] += e.get("dur", 0)
        calls[(category, e["name"])] += 1
    busy = union_ms([(e["ts"], min(t1, e["ts"] + e.get("dur", 0))) for e in gpu])
    return {
        "passes": passes,
        "wall_ms_per_pass": (t1 - t0) / 1000 / passes,
        "gpu_busy_ms_per_pass": busy / passes,
        "kernels_per_pass": len(kernels) / passes,
        "by_category_ms": {k: v / 1000 / passes for k, v in by_category.most_common()},
        "top_kernels": [
            {
                "name": name,
                "category": category,
                "ms_per_pass": dur / 1000 / passes,
                "calls_per_pass": calls[(category, name)] / passes,
            }
            for (category, name), dur in by_name.most_common(top)
        ],
    }


def format_summary(summary: dict, ms_median: float | None = None) -> str:
    """Human-readable table for analyze_trace output."""
    busy = summary["gpu_busy_ms_per_pass"]
    lines = []
    if ms_median is not None:
        lines.append(f"CUDA-event median, one graph replay (unprofiled): {ms_median:.3f} ms")
    lines += [
        f"profiled passes:    {summary['passes']}",
        f"wall ms/pass:       {summary['wall_ms_per_pass']:.3f}  (inflated by the profiler)",
        f"GPU-busy ms/pass:   {busy:.3f}",
        f"kernels per pass:   {summary['kernels_per_pass']:.0f}",
        "",
        f"{'category':16s} {'ms/pass':>9s} {'% busy':>7s}",
    ]
    for category, ms in summary["by_category_ms"].items():
        lines.append(f"{category:16s} {ms:9.3f} {100 * ms / busy if busy else 0:6.1f}%")
    lines += ["", "top kernels (ms/pass, calls/pass):"]
    for kernel in summary["top_kernels"]:
        lines.append(
            f"  {kernel['ms_per_pass']:7.3f} {kernel['calls_per_pass']:5.1f}  "
            f"{kernel['category']:14s} {kernel['name'][:90]}"
        )
    return "\n".join(lines)


def parse_ours(spec: str, available: list[str], parser: argparse.ArgumentParser) -> list[str]:
    names = available if spec == "all" else [n for n in spec.split(",") if n]
    for name in names:
        if name not in available:
            parser.error(f"--ours takes ops from {available}, or 'all'")
    return names


def engine_kwargs(engine_cls: type, **wanted: object) -> tuple[dict, list[str]]:
    """Keep the constructor arguments this Engine accepts, so the tool works before and
    after the engine gains options such as packed_qkv. Also return the dropped ones."""
    accepted = inspect.signature(engine_cls.__init__).parameters
    keep = {k: v for k, v in wanted.items() if k in accepted and v is not None}
    dropped = [k for k, v in wanted.items() if v not in (None, False) and k not in accepted]
    return keep, dropped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["dllm", "ar"], default="dllm")
    parser.add_argument("--ours", default="", help="comma-separated ops on our kernels, or 'all'")
    parser.add_argument("--packed-qkv", action="store_true", help="if the Engine supports it")
    parser.add_argument(
        "--p2",
        action="store_true",
        help="profile a 64-row P2 fused commit and next-block window-0 denoise pass",
    )
    parser.add_argument(
        "--L", type=int, default=128, help="valid KV length including the pass's own rows"
    )
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--bucket", type=int, default=None, help="attention length bucket")
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--profile-passes", type=int, default=5)
    parser.add_argument("--timing-iters", type=int, default=30, help="at least 20")
    parser.add_argument("--out-dir", type=Path, default=Path("results/profile_engine"))
    return parser


def main() -> None:
    import torch

    from dllm import ops

    parser = build_parser()
    args = parser.parse_args()
    ours = parse_ours(args.ours, list(ops.available()), parser)
    if args.p2 and args.model != "dllm":
        parser.error("--p2 requires --model dllm")
    rows = 64 if args.p2 else (32 if args.model == "dllm" else 1)
    if not rows <= args.L <= args.capacity:
        parser.error(f"--L must be between {rows} and --capacity ({args.capacity})")
    if args.bucket is not None and args.bucket < 1:
        parser.error("--bucket must be positive")
    if args.profile_passes < 1:
        parser.error("--profile-passes must be at least 1")
    if args.timing_iters < 20:
        parser.error("--timing-iters must be at least 20")
    if not torch.cuda.is_available():
        parser.error("this tool needs a CUDA device")
    run(args, ours, rows)


def run(args: argparse.Namespace, ours: list[str], rows: int) -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from dllm import ops
    from dllm.config import BLOCK
    from dllm.engine import Engine
    from dllm.models import load
    from dllm.results import ResultWriter
    from dllm.timing import benchmark

    model, tokenizer = load(args.model, local_only=True)
    kwargs, dropped = engine_kwargs(
        Engine,
        mode=args.model,
        capacity=args.capacity,
        bucket=args.bucket,
        packed_qkv=args.packed_qkv,
        p2=args.p2,
        graphs=True,
    )
    if dropped:
        print(f"warning: this Engine does not accept {dropped}; ignoring them")
    start = args.L - rows
    with torch.inference_mode():
        engine = Engine(model, **kwargs)
        # Real activations: prefill the first `start` slots with stock ops. The pass fills
        # its own `rows` slots itself, so the cache holds L valid keys when it runs.
        words = tokenizer.encode(TEXT)
        stream = torch.tensor((words * (args.L // len(words) + 1))[: args.L], device=model.device)
        for name in ops.available():
            ops.set_backend(name, "torch")
        if start:
            engine._prefill(stream[:start])
        engine.net.start.fill_(start)
        if args.p2:
            engine.ids.copy_(stream[start : start + BLOCK])
            engine.guess.copy_(stream[start + BLOCK : start + BLOCK + 1])
        else:
            engine.ids.copy_(stream[start:])
        engine.window.copy_(torch.tensor([0, 8], dtype=torch.int32))
        for name in ours:
            ops.set_backend(name, "ours")
        length = engine._length(start, rows)
        if args.p2:
            body = lambda: engine._commit_denoise(length, args.tau)
        elif args.model == "dllm":
            body = lambda: engine._denoise(length, args.tau)
        else:
            body = lambda: engine._ar_step(length)
        graph, _ = engine._capture(body)
        ms_median = benchmark(graph.replay, repeats=args.timing_iters)
        graph.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with record_function("ENGINE_SPAN"):
                for _ in range(args.profile_passes):
                    with record_function("ENGINE_PASS"):
                        graph.replay()
                torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.json"
            prof.export_chrome_trace(str(trace))
            summary = analyze_trace(trace)

    print(
        f"{args.model}: L={args.L} rows={rows} attention length={length} "
        f"ours={','.join(ours) or 'none'} packed_qkv={'packed_qkv' in kwargs and args.packed_qkv}"
    )
    print(format_summary(summary, ms_median))
    writer = ResultWriter(
        args.out_dir.name,
        {
            "model": args.model,
            "tau": args.tau,
            "ours": ours,
            "L": args.L,
            "rows": rows,
            "attention_length": length,
            "capacity": args.capacity,
            "bucket": getattr(engine, "effective_bucket", engine.bucket),
            "packed_qkv": bool(kwargs.get("packed_qkv")),
            "p2": bool(args.p2),
            "profile_passes": args.profile_passes,
            "timing_iters": args.timing_iters,
        },
        root=args.out_dir.parent,
    )
    writer.write({"ms_median": ms_median, **summary})
    print(f"wrote {writer.path}")


if __name__ == "__main__":
    main()
