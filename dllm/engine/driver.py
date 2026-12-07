"""Stage-1 driver: the reference decode loop on static storage, one CUDA Graph per pass.

`Engine.generate` follows `dllm.reference_decode.decode` (docs/INTERFACES.md §3.6) step
for step, and `Engine.ar_generate` follows `ar_decode`. The differences are where the
state lives and how a pass runs:

- K/V live in `SinglePass`'s static cache. The host tracks the committed length and
  writes it to the device-side `q_start` before each pass.
- The current block's 32 tokens live in a static device buffer that `select_commit`
  updates in place, so a denoise pass needs no host round trip for the tokens.
- Denoise, commit and AR passes are captured as CUDA Graphs, one per attention length
  bucket (and per tau, op backend set and QKV packing). Prefill runs eagerly.
- Each pass ends with one 4-int device-to-host copy, the only synchronization:
  `[n_committed, window_done, block_done, stop]`.

The stock `block_attention` reads every cache slot it is given, so each pass sees only
the first `bucket * ceil((q_start + M) / bucket)` slots. Slots past `q_start + M` are
masked either way, so the bucket changes the cost, not the result.

When the K2 kernel (`block_attention="ours"`) is active it bounds its own work by
`q_start`, so the default bucket becomes the whole capacity: one graph per pass kind
instead of one per length bucket. Prefill then also runs K2 when the prompt rows are
block-aligned (or a single row); otherwise it uses PyTorch SDPA over a bucketed length.
An explicit `bucket` always wins (0 or less means the whole capacity).
"""

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import PreTrainedModel

from .. import ops
from ..config import BLOCK, EOS, MASK, SUB_BLOCK
from .eos import eos_ready
from .single_pass import SinglePass


@dataclass
class Stats:
    """Counts for the last generation. passes excludes prefill."""

    prompt_tokens: int = 0
    gen_tokens: int = 0
    passes: int = 0
    denoise: int = 0
    commit: int = 0
    captures: int = 0
    p2_attempts: int = 0
    p2_hits: int = 0


class Engine:
    """Batch-one decoder for one model. mode is "dllm" (Fast-dLLM v2) or "ar" (Qwen2.5)."""

    @torch.inference_mode()
    def __init__(
        self,
        model: PreTrainedModel,
        mode: str = "dllm",
        capacity: int = 4096,
        bucket: int | None = None,
        graphs: bool = True,
        packed_qkv: bool = False,
        early_stop: bool = True,
        p2: bool = False,
    ) -> None:
        if mode not in ("dllm", "ar"):
            raise ValueError("Choose mode='dllm' or 'ar'.")
        if p2 and mode != "dllm":
            raise ValueError("p2 is supported only in mode='dllm'.")
        self.mode, self.capacity, self.bucket = mode, capacity, bucket
        self.packed_qkv, self.early_stop, self.p2 = packed_qkv, early_stop, p2
        self.p2_packed = True
        self.net = SinglePass(
            model, capacity, BLOCK if mode == "dllm" else 1, packed_qkv=packed_qkv
        )
        device = self.net.start.device
        self.graphs = graphs and device.type == "cuda"
        long = dict(device=device, dtype=torch.long)
        # Static inputs the captured passes read; the host only ever copies into them.
        self.ids = torch.full((BLOCK if mode == "dllm" else 1,), MASK, **long)
        self.ids64 = torch.full((2 * BLOCK,), MASK, **long) if mode == "dllm" else None
        self.guess = torch.zeros(1, **long) if mode == "dllm" else None
        self.one = torch.ones(1, **long) if mode == "dllm" else None
        self.window = torch.zeros(2, device=device, dtype=torch.int32)
        self.windows = torch.tensor(
            [[lo, lo + SUB_BLOCK] for lo in range(0, BLOCK, SUB_BLOCK)],
            device=device,
            dtype=torch.int32,
        )
        self.gen_start = torch.zeros(1, **long)
        self.seed = torch.zeros(1, **long)
        if mode == "dllm":
            stops = [EOS]  # the reference stops on <|im_end|> only
        else:
            eos = model.generation_config.eos_token_id
            stops = [eos] if isinstance(eos, int) else list(eos)
        self.stop_ids = torch.tensor(stops, **long)
        self.host = torch.zeros(6, dtype=torch.int32, pin_memory=self.graphs)
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.captured: dict[tuple, tuple[torch.cuda.CUDAGraph, Tensor]] = {}
        self.stats = Stats()

    @property
    def effective_bucket(self) -> int:
        """Attention length granularity: the whole capacity when K2 is on, else 256."""
        if self.bucket is not None:
            return self.capacity if self.bucket <= 0 else self.bucket
        return self.capacity if ops.available()["block_attention"] == "ours" else 256

    @property
    def prefill_attention(self) -> str:
        """Prefill attention backend: "ours", "ours_if_aligned" (AR prompts) or "torch"."""
        if ops.available()["block_attention"] == "ours":
            return "ours" if self.mode == "dllm" else "ours_if_aligned"
        return "torch"

    # Pass bodies. Each reads the static buffers and returns int32[4] status on the device.

    def _denoise(self, length: int, tau: float) -> Tensor:
        logits = self.net.forward(self.ids, length, packed_qkv=self.packed_qkv)
        stats = ops.select_commit(logits, self.ids, self.window, tau, MASK)
        if self.p2:
            self.guess.copy_(logits[-1].argmax().view(1))
        stop = eos_ready(self.ids, self.gen_start, MASK, self.stop_ids)
        return torch.cat((stats, stop.int()))

    def _commit(self, length: int) -> Tensor:
        logits = self.net.forward(self.ids, length, packed_qkv=self.packed_qkv)
        self.seed.copy_(logits[-1].argmax().view(1))
        stop = (self.seed == EOS).int()
        return torch.cat((stop.new_zeros(3), stop))

    def _commit_denoise(self, length: int, tau: float) -> Tensor:
        """Commit self.ids and speculatively denoise window 0 of the next block with self.guess."""
        self.ids64[:BLOCK].copy_(self.ids)
        self.ids64[BLOCK:].fill_(MASK)
        self.ids64[BLOCK : BLOCK + 1].copy_(self.guess)
        logits = self.net.forward(
            self.ids64, length, packed=self.p2_packed, packed_qkv=self.packed_qkv
        )
        self.seed.copy_(logits[BLOCK - 1].argmax().view(1))
        commit_stop = (self.seed == EOS).int()
        hit = (self.seed == self.guess).int()
        next_ids = self.ids64[BLOCK:]
        stats = ops.select_commit(
            logits[BLOCK:], next_ids, self.windows[0], tau, MASK
        )
        next_stop = eos_ready(next_ids, self.one, MASK, self.stop_ids).int()
        return torch.cat((stats, next_stop, commit_stop, hit))

    def _ar_step(self, length: int) -> Tensor:
        logits = self.net.forward(
            self.ids, length, last_only=True, packed_qkv=self.packed_qkv
        )
        self.ids.copy_(logits[-1].argmax().view(1))
        stop = torch.isin(self.ids, self.stop_ids).int()
        return torch.cat((stop.new_zeros(3), stop))

    def _length(self, q_start: int, rows: int) -> int:
        end = q_start + rows
        if end > self.capacity:
            raise ValueError(
                f"Sequence needs {end} cache slots; raise capacity above {self.capacity}."
            )
        b = self.effective_bucket
        return min(self.capacity, -(-end // b) * b)

    def _run(self, key: tuple, body: Callable[[], Tensor]) -> list[int]:
        """Run one pass (replaying its graph if enabled) and return its status on the host."""
        if not self.graphs:
            out = body()
        else:
            graph, out = self._graph(key, body)
            graph.replay()
        dst = self.host[: out.numel()]
        dst.copy_(out, non_blocking=self.graphs)
        if self.graphs:
            torch.cuda.current_stream().synchronize()
        return dst.tolist()

    def _graph(self, key: tuple, body: Callable[[], Tensor]) -> tuple:
        """Captured graph for key under the current op backends, capturing on first use."""
        key = (
            *key,
            self.packed_qkv,
            self.p2,
            self.p2_packed,
            os.environ.get("DLLM_K2_VERSION"),
            os.environ.get("DLLM_K2_ROWS"),
            os.environ.get("DLLM_K2_CHUNK"),
            tuple(sorted(ops.available().items())),
        )
        if key not in self.captured:
            self.captured[key] = self._capture(body)
        return self.captured[key]

    @torch.inference_mode()
    def prepare(self, total: int, tau: float | Iterable[float] = 0.9) -> None:
        """Capture every graph a sequence of up to total tokens needs, outside any timing.

        Call before generating (warm-up passes write junk into cache slots that the next
        prefill or commit overwrites before anything reads them). Without it, graphs are
        captured lazily the first time a length bucket is reached.
        """
        if not self.graphs:
            return
        taus = (float(tau),) if isinstance(tau, (int, float)) else tuple(float(t) for t in tau)
        rows = len(self.ids)
        lengths = sorted({self._length(q, rows) for q in range(total - rows + 1)})
        for length in lengths:
            self.net.start.fill_(length - rows)
            if self.mode == "ar":
                self._graph(("ar", length), lambda length=length: self._ar_step(length))
                continue
            self.window.zero_()
            for t in taus:
                self._graph(
                    ("denoise", length, t),
                    lambda length=length, tau=t: self._denoise(length, tau),
                )
            self._graph(("commit", length), lambda length=length: self._commit(length))
        if self.mode == "dllm" and self.p2 and total >= 2 * BLOCK and self.capacity >= 2 * BLOCK:
            p2_lengths = sorted(
                {self._length(q, 2 * BLOCK) for q in range(total - 2 * BLOCK + 1)}
            )
            for length in p2_lengths:
                self.net.start.fill_(length - 2 * BLOCK)
                for t in taus:
                    self._graph(
                        ("p2", length, t),
                        lambda length=length, tau=t: self._commit_denoise(length, tau),
                    )

    def _capture(self, body: Callable[[], Tensor]) -> tuple:
        """Warm up and capture body without changing the visible state.

        Warm-up runs execute for real, so restore the token buffer each body may mutate.
        Their cache writes go to the pass's own slots and the replay rewrites them.
        """
        saved = self.ids.clone()
        saved_guess = self.guess.clone() if self.guess is not None else None
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
                self.ids.copy_(saved)
                if saved_guess is not None:
                    self.guess.copy_(saved_guess)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = body()
        self.ids.copy_(saved)
        if saved_guess is not None:
            self.guess.copy_(saved_guess)
        self.stats.captures += 1
        return graph, out

    def _prefill(self, ids: Tensor, last_only: bool = False, skip_head: bool = False) -> Tensor:
        """Eager prefill with HF's unpacked GEMM shapes (see SinglePass.forward).

        K2 runs the prefill when it is on and the rows are one or a multiple of BLOCK
        (its supported query lengths), over exactly the prompt's cache slots. Otherwise
        PyTorch SDPA runs over a bucketed length.
        """
        if len(ids) > self.capacity:
            raise ValueError(
                f"Prompt of {len(ids)} tokens exceeds capacity {self.capacity}; raise capacity."
            )
        self.net.start.fill_(0)
        use_k2 = ops.available()["block_attention"] == "ours" and (
            len(ids) == 1 or len(ids) % BLOCK == 0
        )
        if use_k2:
            return self.net.forward(
                ids,
                len(ids),
                last_only,
                packed=False,
                packed_qkv=False,
                stock_attention=False,
                skip_head=skip_head,
            )
        b = 256 if self.bucket is None else (self.capacity if self.bucket <= 0 else self.bucket)
        length = min(self.capacity, -(-len(ids) // b) * b)
        return self.net.forward(
            ids,
            length,
            last_only,
            packed=False,
            packed_qkv=False,
            stock_attention=True,
            skip_head=skip_head,
        )

    @torch.inference_mode()
    def generate(self, ids: Tensor, max_new_tokens: int = 64, tau: float = 0.9) -> Tensor:
        """Same contract and output as reference_decode.decode."""
        if self.mode != "dllm":
            raise ValueError("generate() is the dLLM loop; use ar_generate() in AR mode.")
        if ids.ndim != 1 or not ids.numel():
            raise ValueError("Pass one nonempty prompt as a 1-D token tensor.")
        n = len(ids)
        n_blocks = max_new_tokens // BLOCK
        if n > self.capacity:
            raise ValueError(
                f"Prompt of {n} tokens exceeds capacity {self.capacity}; raise capacity."
            )
        if n_blocks > 0 and n % BLOCK != 0 and (n // BLOCK + 1) * BLOCK > self.capacity:
            need = (n // BLOCK + 1) * BLOCK
            raise ValueError(
                f"Sequence needs {need} cache slots; raise capacity above {self.capacity}."
            )
        seq = ids.new_full((n + (max_new_tokens // BLOCK + 2) * BLOCK,), MASK)
        seq[:n] = ids
        size, cached, stopped = n, 0, False
        self.stats = Stats(prompt_tokens=n, captures=self.stats.captures)
        if n > BLOCK:
            cached = n // BLOCK * BLOCK
            logits = self._prefill(seq[:cached], skip_head=(n % BLOCK != 0))
            if n % BLOCK == 0:
                seq[size] = logits[-1].argmax()
                stopped = int(seq[size]) == EOS
                size += 1
        p2_primed = False
        p2_window0_done = False
        for block_idx in range(n_blocks):
            if stopped:
                break
            start = size
            size += BLOCK - start % BLOCK
            first = size - BLOCK  # block-aligned start of this block in seq
            filled = start - first  # prompt tail or seed tokens ahead of the MASKs
            if p2_primed:
                self.ids.copy_(self.ids64[BLOCK:])
                start_window = 1 if p2_window0_done else 0
                p2_primed = False
                p2_window0_done = False
            else:
                self.ids.copy_(seq[first:size])
                start_window = 0
            self.gen_start.fill_(filled)
            self.net.start.fill_(cached)
            length = self._length(cached, BLOCK)
            for w in range(start_window, BLOCK // SUB_BLOCK):
                lo = w * SUB_BLOCK
                if lo + SUB_BLOCK <= filled:
                    continue  # no MASK in this window
                self.window.copy_(self.windows[w])
                while True:
                    _, window_done, _, win_stopped = self._run(
                        ("denoise", length, tau), lambda: self._denoise(length, tau)
                    )
                    self.stats.denoise += 1
                    stopped = stopped or bool(win_stopped)
                    if (self.early_stop and stopped) or window_done:
                        break
                if self.early_stop and stopped:
                    break
            seq[first:size] = self.ids
            if self.early_stop and stopped:
                break
            has_next_block = (block_idx + 1 < n_blocks) and not stopped
            if self.p2 and has_next_block and cached + 2 * BLOCK <= self.capacity:
                length2 = self._length(cached, 2 * BLOCK)
                _, w0_done, _, next_stop, commit_stop, hit = self._run(
                    ("p2", length2, tau), lambda: self._commit_denoise(length2, tau)
                )
                self.stats.p2_attempts += 1
                self.stats.commit += 1
                seq[size] = self.seed[0]
                size += 1
                cached += BLOCK
                if hit:
                    self.stats.p2_hits += 1
                if commit_stop:
                    stopped = True
                    break
                if hit:
                    if self.early_stop and next_stop:
                        next_end = size + (BLOCK - size % BLOCK)
                        seq[next_end - BLOCK : next_end] = self.ids64[BLOCK:]
                        size = next_end
                        stopped = True
                        break
                    p2_primed = True
                    p2_window0_done = bool(w0_done)
            else:
                *_, commit_stop = self._run(("commit", length), lambda: self._commit(length))
                self.stats.commit += 1
                seq[size] = self.seed[0]
                size += 1
                cached += BLOCK
                stopped = stopped or bool(commit_stop)
        self.stats.passes = self.stats.denoise + self.stats.commit
        out = seq[:size]
        hits = (out[n:] == EOS).nonzero()
        out = out[: n + int(hits[0, 0]) + 1] if len(hits) else out
        self.stats.gen_tokens = len(out) - n
        return out

    @torch.inference_mode()
    def ar_generate(self, ids: Tensor, max_new_tokens: int = 64) -> Tensor:
        """Greedy decoding; same output as reference_decode.ar_decode."""
        if self.mode != "ar":
            raise ValueError("ar_generate() needs an Engine built with mode='ar'.")
        if ids.ndim != 1 or not ids.numel():
            raise ValueError("Pass one nonempty prompt as a 1-D token tensor.")
        n = len(ids)
        self.stats = Stats(prompt_tokens=n, captures=self.stats.captures)
        if max_new_tokens <= 0:
            return ids.clone()
        if n > self.capacity:
            raise ValueError(
                f"Prompt of {n} tokens exceeds capacity {self.capacity}; raise capacity."
            )
        if max_new_tokens > 1 and n >= self.capacity:
            raise ValueError(
                f"Sequence needs {n + 1} cache slots; raise capacity above {self.capacity}."
            )
        seq = ids.new_empty(n + max_new_tokens)
        seq[:n] = ids
        self.stats = Stats(prompt_tokens=n, captures=self.stats.captures)
        self.ids.copy_(self._prefill(ids, last_only=True)[-1].argmax().view(1))
        seq[n] = self.ids[0]
        stopped = bool(torch.isin(self.ids, self.stop_ids))
        pos = n  # index in seq of the newest token, which is also its cache slot
        while not stopped and pos - n + 1 < max_new_tokens:
            self.net.start.fill_(pos)
            length = self._length(pos, 1)
            *_, stopped = self._run(("ar", length), lambda: self._ar_step(length))
            self.stats.passes += 1
            pos += 1
            seq[pos] = self.ids[0]
        self.stats.gen_tokens = pos - n + 1
        return seq[: pos + 1]
