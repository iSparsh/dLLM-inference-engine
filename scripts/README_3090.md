# RTX 3090 Cross-GPU Replication Guide (Ampere SM 8.6)

Replicates the locked G4 benchmark suite on a desktop `NVIDIA GeForce RTX 3090` (24 GB VRAM, Ampere SM 8.6) to compare against `RTX 4060 Laptop GPU` (Ada SM 8.9) and Euler `RTX 4000 Ada` (Ada SM 8.9).

## Commands to run on the RTX 3090 machine

```bash
cd dLLM-inference-engine
git fetch origin
git switch main || git switch --track origin/main
git pull --ff-only
bash scripts/run_3090_g4.sh
```

Notes:
- Adjust `CUDA_HOME` if your CUDA 12/13 toolkit is outside `/opt/cuda` (for example `CUDA_HOME=/usr/local/cuda bash scripts/run_3090_g4.sh`).
- If CUDA `llama.cpp` is built on the machine with the BF16 GGUF checkpoint, you can also run:
  ```bash
  uv run --locked python bench/run_llamacpp.py \
    --llama-bench /path/to/llama-bench \
    --llama-cli /path/to/llama-cli \
    --bf16-gguf /path/to/qwen2.5-1.5b-instruct-bf16.gguf \
    --f16-gguf /path/to/qwen2.5-1.5b-instruct-f16.gguf \
    --out-dir llamacpp_3090 --skip-power-check
  ```

## Message for Sadman

> Hey Sadman — `main` now has the full 5-op CUDA engine + P1/P2 + AR + G4 benchmark grid scripts ready to go! Could you run `git pull --ff-only && bash scripts/run_3090_g4.sh` on your RTX 3090 box and send back `results/{ops_3090,grid_3090,g4_gsm8k_3090}` (or open a small results PR)? That will give us the Ampere RTX 3090 comparison numbers next to RTX 4060 Laptop and Euler RTX 4000 Ada for the final report!
