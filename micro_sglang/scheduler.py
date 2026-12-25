"""Sequences and the cache-aware continuous-batching scheduler.

Two things separate this from a plain vLLM-style scheduler:

1. **Prefix reuse.**  When a request arrives we ask the radix tree for its
   longest cached prefix (``RadixCache.match``).  Those KV slots are locked and
   the sequence only prefills the *uncached suffix*.
2. **Cache-aware ordering.**  With ``--schedule-policy lpm`` the waiting queue
   is ordered by longest-cached-prefix first, so requests that share a prompt
   prefix run together and keep the cache hot (SGLang's default policy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import torch

from .config import ModelConfig
from .memory_pool import MemoryPool, OutOfMemoryError, pad_slot_table
from .radix_cache import RadixCache
from .sampler import SamplingParams


class SequenceStatus(Enum):
    WAITING = 0
    RUNNING = 1
    FINISHED = 2


@dataclass
class Sequence:
    seq_id: int
    request_id: str
    tokens: List[int]                 # prompt + generated tokens so far
    prompt_len: int
    sampling_params: SamplingParams
    status: SequenceStatus = SequenceStatus.WAITING
    slots: List[int] = field(default_factory=list)        # one KV slot per token
    written_len: int = 0                                  # tokens whose KV is in the pool
    prefix_len: int = 0                                   # tokens served from cache
    prefix_slots: List[int] = field(default_factory=list) # locked cache slots
    finish_reason: Optional[str] = None

    @property
    def generated_len(self) -> int:
        return len(self.tokens) - self.prompt_len

    @property
    def uncached_len(self) -> int:
        return len(self.tokens) - self.prefix_len


@dataclass
class Batch:
    seqs: List[Sequence]
    input_ids: torch.Tensor          # [batch, q_len]  (prefill: uncached suffix)
    positions: torch.Tensor          # [batch, q_len]
    seq_lens: torch.Tensor           # [batch] full length after this step
    prefix_lens: torch.Tensor        # [batch] tokens already in the KV pool
    slot_table: torch.Tensor         # [batch, max_seq_len]


class Scheduler:
    def __init__(
        self,
        cfg: ModelConfig,
        pool: MemoryPool,
        cache: RadixCache,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        device: str,
        policy: str = "lpm",
        disable_cache: bool = False,
    ):
        self.cfg = cfg
        self.pool = pool
        self.cache = cache
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device
        self.policy = policy
        self.disable_cache = disable_cache

        self.waiting: List[Sequence] = []
        self.running: Dict[int, Sequence] = {}
        self._next_seq_id = 0

    # ------------------------------------------------------------------- queuing

    def add(self, request_id: str, prompt_tokens: List[int], sp: SamplingParams) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            request_id=request_id,
            tokens=list(prompt_tokens),
            prompt_len=len(prompt_tokens),
            sampling_params=sp,
        )
        self._next_seq_id += 1

        if not self.disable_cache:
            _, matched, matched_slots = self.cache.match(seq.tokens)
            # Always leave at least one token to prefill: its hidden state is
            # what produces the first logits (SGLang does the same).
            matched = max(0, min(matched, len(seq.tokens) - 1))
            if matched < len(matched_slots):
                self.pool.decref(matched_slots[matched:])   # drop the extra lock
            seq.prefix_len = matched
            seq.prefix_slots = matched_slots[:matched]
        self.waiting.append(seq)
        return seq

    def abort(self, request_id: str) -> None:
        for seq in list(self.running.values()):
            if seq.request_id == request_id:
                self._release(seq, cache_it=False)
                del self.running[seq.seq_id]
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = "abort"
        for seq in [s for s in self.waiting if s.request_id == request_id]:
            self._release(seq, cache_it=False)
            self.waiting.remove(seq)
            seq.status = SequenceStatus.FINISHED
            seq.finish_reason = "abort"

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------- batches

    def _alloc(self, n: int) -> Optional[List[int]]:
        """Allocate ``n`` slots, evicting LRU cache entries if we have to."""
        try:
            return self.pool.alloc(n)
        except OutOfMemoryError:
            if self.disable_cache:
                return None
            need = n - self.pool.available
            self.cache.evict(max(need, 1))
            try:
                return self.pool.alloc(n)
            except OutOfMemoryError:
                return None

    def build_prefill_batch(self) -> Optional[Batch]:
        if self.policy == "lpm" and len(self.waiting) > 1:
            # longest cached prefix first -> maximize cache hits / reuse
            self.waiting.sort(key=lambda s: (-s.prefix_len, s.seq_id))

        admitted: List[Sequence] = []
        num_tokens = 0
        while self.waiting:
            seq = self.waiting[0]
            if len(self.running) + len(admitted) >= self.max_num_seqs:
                break
            n_new = seq.uncached_len
            if admitted and num_tokens + n_new > self.max_num_batched_tokens:
                break
            if n_new > self.pool.num_slots:
                raise RuntimeError(
                    f"sequence of {len(seq.tokens)} tokens can never fit in a pool of "
                    f"{self.pool.num_slots} slots (raise --max-total-tokens)"
                )
            slots = self._alloc(n_new)
            if slots is None:
                break
            self.waiting.pop(0)
            seq.slots = seq.prefix_slots + slots
            seq.status = SequenceStatus.RUNNING
            self.running[seq.seq_id] = seq
            admitted.append(seq)
            num_tokens += n_new

        if not admitted:
            return None

        b = len(admitted)
        seq_lens_list = [len(s.tokens) for s in admitted]
        suffix_lens = [s.uncached_len for s in admitted]
        prefix_lens_list = [s.prefix_len for s in admitted]
        q_len = max(suffix_lens)

        seq_lens = torch.tensor(seq_lens_list, dtype=torch.long, device=self.device)
        prefix_lens = torch.tensor(prefix_lens_list, dtype=torch.long, device=self.device)

        input_ids = torch.zeros(b, q_len, dtype=torch.long, device=self.device)
        positions = torch.arange(q_len, device=self.device).unsqueeze(0).expand(b, q_len).clone()
        for i, s in enumerate(admitted):
            suffix = s.tokens[s.prefix_len:]
            input_ids[i, : len(suffix)] = torch.tensor(suffix, dtype=torch.long, device=self.device)
        positions = positions + prefix_lens.unsqueeze(1)
        positions = positions.masked_fill(
            torch.arange(q_len, device=self.device).unsqueeze(0) >= seq_lens.unsqueeze(1) - prefix_lens.unsqueeze(1),
            0,
        )

        slot_table = pad_slot_table([s.slots for s in admitted], self.device)
        return Batch(admitted, input_ids, positions, seq_lens, prefix_lens, slot_table)

    def build_decode_batch(self) -> Optional[Batch]:
        seqs = list(self.running.values())
        if not seqs:
            return None

        b = len(seqs)
        seq_lens = torch.tensor([len(s.tokens) for s in seqs], dtype=torch.long, device=self.device)
        input_ids = torch.tensor([[s.tokens[-1]] for s in seqs], dtype=torch.long, device=self.device)
        positions = (seq_lens - 1).unsqueeze(1)
        prefix_lens = torch.zeros(b, dtype=torch.long, device=self.device)   # unused in decode
        slot_table = pad_slot_table([s.slots for s in seqs], self.device)
        return Batch(seqs, input_ids, positions, seq_lens, prefix_lens, slot_table)

    # -------------------------------------------------------------------- slots

    def append_slot(self, seq: Sequence) -> bool:
        """Reserve a KV slot for the token just sampled; False if out of memory."""
        slots = self._alloc(1)
        if slots is None:
            return False
        seq.slots.extend(slots)
        return True

    # ------------------------------------------------------------------ release

    def mark_finished(self, seq: Sequence, reason: str) -> None:
        if seq.status == SequenceStatus.FINISHED:
            return
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = reason
        self.running.pop(seq.seq_id, None)
        self._release(seq, cache_it=reason != "abort")

    def _release(self, seq: Sequence, cache_it: bool) -> None:
        """Drop this sequence's references; hand its KV to the radix cache."""
        if seq.prefix_slots:
            self.cache.unlock(self.pool, seq.prefix_slots)
            seq.prefix_slots = []
        owned = seq.slots[seq.prefix_len:]
        cached_len = min(seq.written_len, len(seq.slots))
        if cache_it and not self.disable_cache and cached_len > 0:
            # The tree takes a reference on the *new* part of the sequence and
            # reuses whatever prefix other requests already cached.  Only tokens
            # whose KV has actually been written are cached.
            self.cache.insert(seq.tokens[:cached_len], seq.slots[:cached_len])
        self.pool.decref(owned)
        seq.slots = []
