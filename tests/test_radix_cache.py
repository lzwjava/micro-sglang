"""Tests for the radix tree + token pool, without any model.

Run with::

    python -m pytest tests -q          # or
    python tests/test_radix_cache.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micro_sglang.memory_pool import MemoryPool
from micro_sglang.radix_cache import RadixCache


def make_cache(num_slots: int = 256, kv_heads: int = 2, head_dim: int = 8, layers: int = 2):
    pool = MemoryPool(layers, num_slots, kv_heads, head_dim, "cpu", __import__("torch").float32)
    return pool, RadixCache(pool)


def test_miss_then_hit():
    pool, cache = make_cache()
    tokens = list(range(10))

    _, matched, slots = cache.match(tokens)
    assert matched == 0 and slots == []

    owned = pool.alloc(len(tokens))
    cache.insert(tokens, owned)
    pool.decref(owned)                        # request finished, tree owns them now
    assert pool.ref_count[owned[0]] == 1

    _, matched, hit_slots = cache.match(tokens + [99])
    assert matched == len(tokens)
    assert hit_slots == owned
    assert pool.ref_count[owned[0]] == 2      # locked by the new request
    cache.unlock(pool, hit_slots)
    assert pool.ref_count[owned[0]] == 1


def test_partial_prefix_and_branching():
    pool, cache = make_cache()
    a = [1, 2, 3, 4, 5]
    b = [1, 2, 3, 9, 9]

    s1 = pool.alloc(len(a))
    cache.insert(a, s1)
    pool.decref(s1)

    _, matched, _ = cache.match(b)
    assert matched == 3                       # shares 1,2,3

    s2 = pool.alloc(len(b))
    cache.insert(b, s2)
    pool.decref(s2)

    # inserting b splits a's node into [1,2,3] -> [4,5] and adds [9,9]
    assert cache.pretty().count("tok") >= 2
    _, matched_a, _ = cache.match(a)
    _, matched_b, _ = cache.match(b)
    assert matched_a == 5 and matched_b == 5


def test_lock_prevents_eviction():
    pool, cache = make_cache(num_slots=32)
    a = list(range(16))

    s1 = pool.alloc(len(a))
    cache.insert(a, s1)
    pool.decref(s1)

    _, _, locked = cache.match(a)             # a live request depends on it
    assert pool.available == 32 - 16

    freed = cache.evict(16)
    assert freed == 0 and pool.available == 32 - 16

    cache.unlock(pool, locked)
    freed = cache.evict(16)
    assert freed == 16 and pool.available == 32


def test_eviction_is_lru():
    pool, cache = make_cache(num_slots=16)
    old, new = [1, 2, 3, 4], [5, 6, 7, 8]
    for toks in (old, new):
        s = pool.alloc(len(toks))
        cache.insert(toks, s)
        pool.decref(s)

    cache.match(new)                          # touch `new` -> `old` is LRU
    cache.evict(1)
    _, matched_old, _ = cache.match(old)
    _, matched_new, _ = cache.match(new)
    assert matched_old == 0 and matched_new == 4


def test_slot_refcounts_balance():
    pool, cache = make_cache()
    seqs = [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 5], [7, 8]]
    for toks in seqs:
        _, _, locked = cache.match(toks)
        slots = pool.alloc(len(toks) - len(locked))
        all_slots = list(locked) + slots
        assert len(all_slots) == len(toks)
        cache.insert(toks, all_slots)
        cache.unlock(pool, locked)
        pool.decref(slots)
    # nothing is in flight -> every slot has exactly one owner (the tree)
    assert all(r == 1 for r in pool.ref_count if r != 0)
    assert pool.used == cache.cached_slots


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all radix-cache tests passed")
