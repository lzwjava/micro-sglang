"""KV memory pool: flat token slots with reference counting.

Unlike ``micro-vllm`` (fixed-size *pages*), SGLang allocates KV cache in
**single-token slots** out of one big pool::

    k_cache[layer] : [num_slots, num_kv_heads, head_dim]

A token slot is identified by an integer index.  Sequences own ranges of
slots (``seq.slots``), and the radix tree (``radix_cache.py``) owns the slots
of every cached prefix.  Slots are reference counted, so the same physical
KV can be burned by many requests at once — that is what makes prefix sharing
free instead of a copy.

This module also has the small attention helpers that know how to (a) write
new K/V into slots and (b) gather a sequence's slots into a contiguous tensor
for ``scaled_dot_product_attention``.
"""
from __future__ import annotations

from typing import List

import torch


class OutOfMemoryError(RuntimeError):
    """Raised when the token pool cannot satisfy an allocation."""


class MemoryPool:
    """A single token-slot KV pool shared by every layer and every request."""

    def __init__(
        self,
        num_layers: int,
        num_slots: int,
        num_kv_heads: int,
        head_dim: int,
        device: str,
        dtype,
    ):
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # zeros (not empty) so that a *padded* / never-written slot always holds
        # finite values; garbage/NaN would poison the softmax even when masked.
        shape = (num_layers, num_slots, num_kv_heads, head_dim)
        self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(shape, device=device, dtype=dtype)

        # free slot ids, used as a stack (pop from the end)
        self.free_slots: List[int] = list(range(num_slots - 1, -1, -1))
        self.ref_count: List[int] = [0] * num_slots

    # ------------------------------------------------------------------ stats

    @property
    def available(self) -> int:
        return len(self.free_slots)

    @property
    def used(self) -> int:
        return self.num_slots - len(self.free_slots)

    def usage(self) -> float:
        return self.used / max(self.num_slots, 1)

    # -------------------------------------------------------------- allocate

    def alloc(self, n: int) -> List[int]:
        """Allocate ``n`` fresh slots (ref_count == 1, owned by the caller)."""
        if n > len(self.free_slots):
            raise OutOfMemoryError(
                f"KV pool exhausted: need {n} token slots, have {len(self.free_slots)}. "
                "Lower --max-model-len / --max-num-seqs, raise --max-total-tokens, "
                "or raise --mem-fraction-static."
            )
        slots = self.free_slots[-n:]
        del self.free_slots[-n:]
        for s in slots:
            self.ref_count[s] = 1
        return slots

    def incref(self, slots: List[int]) -> None:
        for s in slots:
            self.ref_count[s] += 1

    def decref(self, slots: List[int]) -> int:
        """Drop one reference per slot; returns how many slots became free."""
        freed = 0
        for s in slots:
            self.ref_count[s] -= 1
            if self.ref_count[s] < 0:  # pragma: no cover - guard against bugs
                raise RuntimeError(f"slot {s} ref_count went negative")
            if self.ref_count[s] == 0:
                self.free_slots.append(s)
                freed += 1
        return freed

    def per_layer(self):
        for l in range(self.num_layers):
            yield self.k_cache[l], self.v_cache[l]


# --------------------------------------------------------------------------- attention helpers


def store_prefill(k_cache, v_cache, slot_table, prefix_lens, seq_lens, k, v):
    """Scatter the KV of the *uncached suffix* into the pool.

    k, v:        [batch, kv_heads, suffix_len, head_dim]
    slot_table:  [batch, max_seq_len]   token j of sequence i lives in slot_table[i, j]
    prefix_lens: [batch] tokens already cached (their KV is already in the pool)
    seq_lens:    [batch] full length after this prefill
    """
    b, heads, suffix_len, dim = k.shape
    t = torch.arange(suffix_len, device=k.device).unsqueeze(0)
    valid = t < (seq_lens - prefix_lens).unsqueeze(1)          # [b, suffix]
    bidx, sidx = valid.nonzero(as_tuple=True)                   # ragged flatten
    abspos = prefix_lens[bidx] + sidx                           # token index inside the sequence
    slots = slot_table[bidx, abspos]                            # [n]
    k_cache[slots] = k[bidx, :, sidx, :]                        # [n, heads, dim]
    v_cache[slots] = v[bidx, :, sidx, :]


def store_decode(k_cache, v_cache, slot_table, seq_lens, k, v):
    """Write one decoded token's KV into its (pre-allocated) slot."""
    bsz = k.shape[0]
    rows = torch.arange(bsz, device=k.device)
    slots = slot_table[rows, seq_lens - 1]
    k_cache[slots] = k[:, :, 0, :]
    v_cache[slots] = v[:, :, 0, :]


def gather_slots(k_cache, v_cache, slot_table):
    """Gather every slot in ``slot_table`` into contiguous per-sequence KV.

    Returns k, v of shape [batch, kv_heads, total_len, head_dim].
    """
    k = k_cache[slot_table].permute(0, 2, 1, 3)
    v = v_cache[slot_table].permute(0, 2, 1, 3)
    return k, v


def make_prefill_mask(prefix_lens: torch.Tensor, seq_lens: torch.Tensor, total: int, q_len: int):
    """Causal mask over absolute token positions, with a shared cached prefix.

    A query at absolute position ``p`` may attend to every key at position
    ``<= p`` — that automatically covers the whole cached prefix (keys
    ``[0, prefix_len)``) plus the causal window of the new suffix.

    Returns bool [batch, 1, q_len, total], True = attend.
    """
    device = prefix_lens.device
    key_pos = torch.arange(total, device=device)
    q_pos = prefix_lens.unsqueeze(1) + torch.arange(q_len, device=device).unsqueeze(0)
    mask = key_pos.view(1, 1, -1) <= q_pos.unsqueeze(-1)                 # [b, q, total]

    valid_q = torch.arange(q_len, device=device).unsqueeze(0) < (seq_lens - prefix_lens).unsqueeze(1)
    mask = mask & valid_q.unsqueeze(-1)
    # Rows for padding positions would be fully masked; point them at key 0 so
    # softmax stays finite (their output is thrown away anyway).
    mask = mask | (~valid_q).unsqueeze(-1) & (key_pos == 0).view(1, 1, -1)
    return mask.unsqueeze(1)


def make_decode_mask(seq_lens: torch.Tensor, total: int) -> torch.Tensor:
    """Padding mask for decode: True = attend. Shape [batch, 1, 1, total]."""
    pos = torch.arange(total, device=seq_lens.device)
    return (pos.unsqueeze(0) < seq_lens.unsqueeze(1))[:, None, None, :]


def pad_slot_table(slot_lists: List[List[int]], device) -> torch.Tensor:
    """Right-pad per-sequence slot lists into a [batch, max_len] int tensor."""
    width = max(len(s) for s in slot_lists)
    out = torch.zeros(len(slot_lists), width, dtype=torch.long, device=device)
    for i, slots in enumerate(slot_lists):
        if slots:
            out[i, : len(slots)] = torch.tensor(slots, dtype=torch.long, device=device)
    return out


__all__ = [
    "MemoryPool",
    "OutOfMemoryError",
    "store_prefill",
    "store_decode",
    "gather_slots",
    "make_prefill_mask",
    "make_decode_mask",
    "pad_slot_table",
]
