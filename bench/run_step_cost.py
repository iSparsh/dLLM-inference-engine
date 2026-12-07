"""Measure full-pass latency, cuBLAS GEMM floor, and break-even tok/pass vs query rows M.

Sweeps M in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256] at cached contexts L in [128, 512]
under CUDA Graph replay, using all 5 CUDA ops + packed QKV (with stock reference attention for
non-32-aligned M in {2, 4, 8, 16, 48} where K2 is restricted to M=1 or multiples of 32), plus
a graph-captured cuBLAS-only linear projection floor using the real checkpoint weights.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dllm import ops
from dllm.config import BLOCK
from dllm.engine.single_pass import SinglePass
from dllm.models import load
from dllm.results import ResultWriter, check_power

M_VALUES = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256)
L_VALUES = (128, 512)
FIVE_OPS = ("add_rmsnorm", "rope_kv_write", "block_attention", "silu_mul", "select_commit")


def summarize_step_cost(rows: list[dict]) -> dict[int, list[dict]]:
    """Group step-cost rows by context length L, computing break-even ratio vs M=1."""
    by_L: dict[int, list[dict]] = {}
    for row in rows:
        by_L.setdefault(int(row["L"]), []).append(dict(row))
    for L, group in by_L.items():
        group.sort(key=lambda r: int(r["M"]))
        m1 = next((float(r["ms_median"]) for r in group if int(r["M"]) == 1), None)
        if m1 is None or m1 <= 0:
            raise ValueError(f"L={L} missing valid M=1 baseline row")
        for r in group:
            r["break_even_tok_per_pass"] = round(float(r["ms_median"]) / m1, 4)
    return dict(sorted(by_L.items()))


def _measure_graph(fn, repeats: int = 30, warmup_s: float = 1.0) -> tuple[float, float]:
    """Warm on a side stream, capture one CUDA Graph, warm replays, return (median, iqr) ms."""
    if repeats < 20:
        raise ValueError("Use at least 20 timed repeats.")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = fn()
    torch.cuda.current_stream().wait_stream(stream)
    del out

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()

    t0 = time.perf_counter()
    n = 0
    while n < 5 or time.perf_counter() - t0 < warmup_s:
        graph.replay()
        n += 1
        if n % 50 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(repeats):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))

    del out, graph
    gc.collect()
    torch.cuda.empty_cache()

    q25, _, q75 = statistics.quantiles(samples, n=4, method="inclusive")
    return float(statistics.median(samples)), float(q75 - q25)


@torch.inference_mode()
def _measure_cublas_floor(
    model: torch.nn.Module, net: SinglePass, m: int, repeats: int
) -> tuple[float, float]:
    """Time graph-captured 28-layer cuBLAS linears + lm_head with real BF16 weights."""
    device = model.device
    hidden = torch.randn(m, 1536, device=device, dtype=torch.bfloat16)
    attn_in = torch.randn(m, 1536, device=device, dtype=torch.bfloat16)
    mlp_in = torch.randn(m, 8960, device=device, dtype=torch.bfloat16)
    layers = model.model.layers

    def fn():
        outs = []
        for i, layer in enumerate(layers):
            w_qkv, b_qkv = net.qkv[i]
            qkv = F.linear(hidden, w_qkv, b_qkv)
            o_out = layer.self_attn.o_proj(attn_in)
            gu_out = F.linear(hidden, net.gate_up[i])
            d_out = layer.mlp.down_proj(mlp_in)
            outs = (qkv, o_out, gu_out, d_out)
        return outs, model.lm_head(hidden)

    med, iqr = _measure_graph(fn, repeats=repeats)
    del hidden, attn_in, mlp_in
    return med, iqr


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="step_cost_4060", help="folder under results/")
    parser.add_argument("--iters", type=int, default=30, help="CUDA-event samples (>= 20)")
    parser.add_argument("--capacity", type=int, default=1024, help="static KV capacity")
    parser.add_argument("--skip-power-check", action="store_true")
    args = parser.parse_args()

    if args.iters < 20:
        parser.error("--iters must be at least 20")
    check_power(skip=args.skip_power_check, require_ac=False)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for bench/run_step_cost.py")

    for name in FIVE_OPS:
        ops.set_backend(name, "ours")

    model, _ = load("dllm", local_only=True)
    net = SinglePass(model, capacity=args.capacity, block_size=BLOCK, packed_qkv=True)

    # Warm GPU clocks before capturing ResultWriter telemetry.
    warm_ids = torch.full((32,), 10, device=model.device, dtype=torch.long)
    net.start.fill_(128)
    t_warm = time.perf_counter()
    while time.perf_counter() - t_warm < 1.0:
        net.forward(warm_ids, args.capacity, packed=True, packed_qkv=True, stock_attention=False)
    torch.cuda.synchronize()
    del warm_ids

    writer = ResultWriter(
        args.out_dir,
        {
            "engine": "ours",
            "model": "dllm",
            "packed_qkv": True,
            "capacity": args.capacity,
            "iters": args.iters,
            "m_values": list(M_VALUES),
            "l_values": list(L_VALUES),
        },
    )

    floor_by_m: dict[int, tuple[float, float]] = {}
    for m in M_VALUES:
        floor_med, floor_iqr = _measure_cublas_floor(model, net, m, args.iters)
        floor_by_m[m] = (floor_med, floor_iqr)
        print(f"cuBLAS floor M={m:3d}: {floor_med:.3f} ms (IQR {floor_iqr:.3f})", flush=True)

    raw_rows: list[dict] = []
    for L in L_VALUES:
        for m in M_VALUES:
            if L + m > args.capacity:
                raise ValueError(f"L={L} + M={m} exceeds capacity={args.capacity}")
            use_k2 = m == 1 or m % 32 == 0
            net.block_size = 1 if m == 1 else BLOCK
            length = args.capacity if use_k2 else L + m
            stock_attention = not use_k2
            attn_backend = "ours" if use_k2 else "torch"

            ids = torch.full((m,), 10, device=model.device, dtype=torch.long)
            net.start.fill_(L)
            med, iqr = _measure_graph(
                lambda: net.forward(
                    ids,
                    length,
                    last_only=False,
                    packed=True,
                    packed_qkv=True,
                    stock_attention=stock_attention,
                ),
                repeats=args.iters,
            )
            del ids
            floor_med, floor_iqr = floor_by_m[m]
            raw_rows.append(
                {
                    "M": m,
                    "L": L,
                    "total_kv": L + m,
                    "block_size": net.block_size,
                    "attention_backend": attn_backend,
                    "ms_median": round(med, 4),
                    "ms_iqr": round(iqr, 4),
                    "cublas_floor_ms": round(floor_med, 4),
                    "cublas_floor_iqr_ms": round(floor_iqr, 4),
                }
            )

    grouped = summarize_step_cost(raw_rows)
    for L in L_VALUES:
        for row in grouped[L]:
            writer.write(row)
            print(
                f"L={row['L']:3d} M={row['M']:3d} ({row['attention_backend']:5s}) | "
                f"pass={row['ms_median']:.3f} ms | floor={row['cublas_floor_ms']:.3f} ms | "
                f"break-even={row['break_even_tok_per_pass']:.3f} tok/pass",
                flush=True,
            )
    print(writer.path)


if __name__ == "__main__":
    main()
