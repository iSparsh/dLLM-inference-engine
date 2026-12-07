# dLLM Inference Engine

ECE 759 (Fall 2026) final project: fast inference for a diffusion language model (Fast-dLLM v2 1.5B) on edge GPUs, compared against its autoregressive twin (Qwen2.5-1.5B-Instruct) running on llama.cpp.

Team: Sparsh Mishra, Munasib Ilham, M Sadman Sakib, Ayesha Shafique.

## Start here

1. **[docs/GUIDE.md](docs/GUIDE.md)** is the plain-language walkthrough. Read this first if the project is new to you.
2. **[docs/explainer.html](docs/explainer.html)** is the visual companion. Download it and open it in a browser.
3. **[docs/PLAN.md](docs/PLAN.md)** is the detailed plan: research questions, what we build, what we measure, schedule.
4. **[docs/setup/ENVIRONMENT.md](docs/setup/ENVIRONMENT.md)** sets up your machine (Linux, Windows via WSL2, macOS) and Euler.
5. **[docs/specs/](docs/specs/README.md)** has the four work slices, written like assignments, and **[docs/INTERFACES.md](docs/INTERFACES.md)** the contracts they code against.

## Layout

| Path | What |
|---|---|
| `dllm/` | The Python package: models, prompts, reference decode loops, experimental commit rules (`commit_rules.py`), op registry, graph-captured engine (`engine/driver.py`, `single_pass.py`, `eos.py`) |
| `csrc/` | Our CUDA kernels (one file per op plus `example_axpy.cu` and `ops.cpp`) |
| `tests/`, `bench/`, `tools/`, `eval/` | Pytest suite (`tests/fixtures/dllm-golden-v1.tar.gz`), benchmarks, utilities (`fetch_golden.sh`, `ncu_kernels.sh`, profilers), GSM8K-100 & trace harness |
| `docs/` | Reports ([`docs/report/`](docs/report/g4-grid.md)), candidate paper ([`docs/paper/`](docs/paper/main.pdf)), plan, guide, explainer, interfaces, specs, setup, research notes |
| `baselines/pilot/` | October pilot benchmarks (reference numbers; not the engine) |
| `scripts/euler/` | Euler cluster Slurm jobs; `scripts/check_macos.sh` checks a Mac setup |

Quick start (Linux or WSL2 with an NVIDIA GPU; see [ENVIRONMENT.md](docs/setup/ENVIRONMENT.md) for `CUDA_HOME` and model cache setup):

```bash
uv sync --locked
tools/fetch_golden.sh
uv run --locked python tools/smoke_test.py
uv run --locked pytest -q -rs
```

### Benchmarks, Evaluation, and Reports

- Engine & microbenchmarks: `bench/bench_op.py`, `bench/bench_generate.py`, `bench/run_waterfall.py`, `bench/run_grid.py`, `bench/run_llamacpp.py`, `bench/run_step_cost.py`
- GSM8K evaluation & trace analysis: `eval/gsm8k.py`, `eval/analyze.py`, `eval/hit_rates.py`, `tools/dump_traces.py`
- Reports: [waterfall](docs/report/waterfall.md), [P1/P2/P3 study](docs/report/p1-p2-p3.md), [trace hit rates](docs/report/hit-rates.md), [G4 benchmark grid](docs/report/g4-grid.md), [step-cost crossover](docs/report/step-cost.md), [accuracy comparison](docs/report/accuracy.md), and [Euler RTX 4000 Ada results](docs/report/euler.md)
- Candidate final report (IEEE LaTeX, work in progress): [PDF](docs/paper/main.pdf), [source](docs/paper/main.tex), [number provenance](docs/paper/provenance.md)
