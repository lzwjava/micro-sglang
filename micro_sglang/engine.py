"""The engine: model + token-slot KV pool + radix cache + scheduler."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import AsyncIterator, Dict, List, Optional

import torch

from .config import EngineArgs, ModelConfig, resolve_model_path
from .memory_pool import MemoryPool
from .model import ModelRunner
from .radix_cache import RadixCache
from .sampler import SamplingParams, sample
from .scheduler import Scheduler

logger = logging.getLogger(__name__)


@dataclass
class RequestOutput:
    request_id: str
    token_id: Optional[int]
    finish_reason: Optional[str]
    token_text: str = ""


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    if requested == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if requested.startswith("cuda") or requested == "mps":
        logger.warning("requested device %r is unavailable, falling back to cpu", requested)
    return "cpu"


def compute_num_slots(cfg: ModelConfig, device: str, args: EngineArgs) -> int:
    """How many token slots fit in the KV pool."""
    per_slot = cfg.bytes_per_slot()
    if args.max_total_tokens > 0:
        return args.max_total_tokens
    if device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        n = int(free * args.mem_fraction_static / per_slot)
    else:
        # CPU / MPS: free memory is not queryable, keep the default modest.
        n = min(cfg.max_model_len * args.max_num_seqs, 8192)
    return max(1, min(n, cfg.max_model_len * args.max_num_seqs))


class LLMEngine:
    """One ``step()`` prefills newly admitted requests and decodes every running
    sequence — continuous batching, but with prefix reuse from the radix tree."""

    def __init__(self, args: EngineArgs):
        self.args = args
        self.cfg: ModelConfig = args.to_model_config()
        self.device = resolve_device(args.device)

        self.runner = ModelRunner(self.cfg, self.device)
        self.tokenizer = self._load_tokenizer(args.tokenizer or self.cfg.model)
        self.eos_ids = self._collect_eos_ids()

        num_slots = compute_num_slots(self.cfg, self.device, args)
        self.pool = MemoryPool(
            self.cfg.num_hidden_layers, num_slots, self.cfg.num_key_value_heads,
            self.cfg.head_dim, self.device, self.runner.dtype,
        )
        self.runner.set_pool(self.pool)
        self.cache = RadixCache(self.pool)
        if args.disable_radix_cache:
            logger.info("radix cache disabled: every request prefills its full prompt")

        self.scheduler = Scheduler(
            self.cfg, self.pool, self.cache,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            device=self.device,
            policy=args.schedule_policy,
            disable_cache=args.disable_radix_cache,
        )
        self._cached_tokens: Dict[str, int] = {}
        logger.info(
            "engine ready: model=%s dtype=%s device=%s kv_slots=%d (%.1f MB of KV cache)",
            self.cfg.model, self.runner.dtype, self.device, num_slots,
            num_slots * self.cfg.bytes_per_slot() / 1e6,
        )

    # ---------------------------------------------------------------- tokenizer

    def _load_tokenizer(self, path: str):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(resolve_model_path(path), trust_remote_code=True)

    def _collect_eos_ids(self) -> set:
        ids = set()
        for attr in ("eos_token_id", "eos_token_ids"):
            v = getattr(self.tokenizer, attr, None)
            if isinstance(v, int):
                ids.add(v)
            elif isinstance(v, (list, tuple)):
                ids.update(v)
        return ids

    # -------------------------------------------------------------- request API

    def add_request(self, request_id: str, prompt_tokens: List[int], sp: SamplingParams) -> None:
        seq = self.scheduler.add(request_id, prompt_tokens, sp)
        self._cached_tokens[request_id] = seq.prefix_len
        if seq.prefix_len:
            logger.debug(
                "request %s reuses %d/%d cached tokens", request_id, seq.prefix_len, len(prompt_tokens)
            )

    def abort_request(self, request_id: str) -> None:
        self.scheduler.abort(request_id)
        self._cached_tokens.pop(request_id, None)

    def cached_tokens(self, request_id: str) -> int:
        """Prefix-cache hit length for a request (pop-free; call forget() later)."""
        return self._cached_tokens.get(request_id, 0)

    def forget_request(self, request_id: str) -> None:
        self._cached_tokens.pop(request_id, None)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_work()

    def stats(self) -> dict:
        st = self.cache.stats()
        st.update(
            {
                "running": len(self.scheduler.running),
                "waiting": len(self.scheduler.waiting),
                "radix_cache": not self.args.disable_radix_cache,
            }
        )
        return st

    # -------------------------------------------------------------------- step

    @torch.inference_mode()
    def step(self) -> List[RequestOutput]:
        outputs: List[RequestOutput] = []

        # 1) prefill newly admitted sequences (uncached suffix only)
        pb = self.scheduler.build_prefill_batch()
        if pb is not None:
            logits = self.runner.forward(
                pb.input_ids, pb.positions, pb.slot_table, pb.prefix_lens, pb.seq_lens, prefill=True
            )
            for seq in pb.seqs:
                seq.written_len = len(seq.tokens)
            b = len(pb.seqs)
            last = logits[torch.arange(b, device=self.device), (pb.seq_lens - pb.prefix_lens) - 1]
            tokens = sample(last, [s.sampling_params for s in pb.seqs], [s.tokens for s in pb.seqs])
            for seq, tok in zip(pb.seqs, tokens):
                if seq.sampling_params.max_tokens <= 0:
                    self.scheduler.mark_finished(seq, "length")
                    outputs.append(RequestOutput(seq.request_id, None, "length"))
                else:
                    self._append_token(seq, tok, outputs)

        # 2) decode every running sequence (newly prefilled + previously running)
        db = self.scheduler.build_decode_batch()
        if db is not None:
            logits = self.runner.forward(
                db.input_ids, db.positions, db.slot_table, db.prefix_lens, db.seq_lens, prefill=False
            )
            for seq in db.seqs:
                seq.written_len = len(seq.tokens)
            tokens = sample(logits[:, 0], [s.sampling_params for s in db.seqs], [s.tokens for s in db.seqs])
            for seq, tok in zip(db.seqs, tokens):
                self._append_token(seq, tok, outputs)

        return outputs

    def _append_token(self, seq, tok: int, outputs: List[RequestOutput]) -> None:
        sp = seq.sampling_params
        is_special_stop = tok in self.eos_ids or bool(sp.stop_token_ids and tok in sp.stop_token_ids)

        if is_special_stop:
            reason: Optional[str] = "stop"
        else:
            if not self.scheduler.append_slot(seq):
                logger.warning("request %s: KV pool exhausted mid-decode", seq.request_id)
                self.scheduler.mark_finished(seq, "length")
                outputs.append(RequestOutput(seq.request_id, None, "length"))
                return
            seq.tokens.append(tok)
            if seq.generated_len >= sp.max_tokens:
                reason = "length"
            elif sp.stop and any(
                st in self.tokenizer.decode(seq.tokens[seq.prompt_len:], skip_special_tokens=True)
                for st in sp.stop
            ):
                reason = "stop"
            else:
                reason = None

        if reason is not None:
            self.scheduler.mark_finished(seq, reason)

        if is_special_stop:
            outputs.append(RequestOutput(seq.request_id, None, reason))
        else:
            token_text = self.tokenizer.decode([tok], skip_special_tokens=False)
            outputs.append(RequestOutput(seq.request_id, tok, reason, token_text))


class AsyncLLMEngine:
    """Async wrapper: runs ``LLMEngine.step`` in a background loop and streams
    per-request token events into asyncio queues."""

    def __init__(self, args: EngineArgs):
        self.engine = LLMEngine(args)
        self._queues: Dict[str, asyncio.Queue] = {}
        self._wakeup = asyncio.Event()
        self._loop_task: Optional[asyncio.Task] = None
        self.model_name = args.served_model_name or args.model

    # passthroughs
    @property
    def tokenizer(self):
        return self.engine.tokenizer

    @property
    def args(self) -> EngineArgs:
        return self.engine.args

    def stats(self) -> dict:
        return self.engine.stats()

    def cached_tokens(self, request_id: str) -> int:
        return self.engine.cached_tokens(request_id)

    def forget_request(self, request_id: str) -> None:
        self.engine.forget_request(request_id)

    def abort(self, request_id: str) -> None:
        self.engine.abort_request(request_id)

    # lifecycle
    def start(self) -> None:
        """Spawn the step loop on the current event loop (idempotent)."""
        loop = asyncio.get_running_loop()
        if self._loop_task is None or self._loop_task.get_loop() is not loop:
            self._wakeup = asyncio.Event()      # events bind to their event loop
            self._loop_task = loop.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        while True:
            await self._wakeup.wait()
            self._wakeup.clear()
            try:
                while self.engine.has_unfinished():
                    outputs = self.engine.step()
                    for o in outputs:
                        q = self._queues.get(o.request_id)
                        if q is not None:
                            q.put_nowait(o)
                    await asyncio.sleep(0)          # let consumers run between steps
            except Exception:                   # never leave a client hanging
                logger.exception("engine step failed")
                for request_id, q in list(self._queues.items()):
                    q.put_nowait(RequestOutput(request_id, None, "error"))

    async def generate(
        self, request_id: str, prompt_tokens: List[int], sp: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        q: asyncio.Queue = asyncio.Queue()
        self.start()
        self._queues[request_id] = q
        self.engine.add_request(request_id, prompt_tokens, sp)
        self._wakeup.set()
        try:
            while True:
                o = await q.get()
                yield o
                if o.finish_reason is not None:
                    break
        finally:
            self._queues.pop(request_id, None)
