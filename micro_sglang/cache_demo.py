"""A model-free walkthrough of the radix cache: ``python -m micro_sglang cache``.

Pretend each integer is a token.  We serve a few prompts one after another and
print the tree plus how many prompt tokens were reused for free.
"""
from __future__ import annotations

import torch

from .memory_pool import MemoryPool
from .radix_cache import RadixCache


def _serve(cache: RadixCache, pool: MemoryPool, tokens):
    """Mimic what the scheduler does for one request."""
    _, matched, locked = cache.match(tokens)
    matched = min(matched, len(tokens) - 1)          # always prefill the last token
    if matched < len(locked):
        pool.decref(locked[matched:])
    locked = locked[:matched]

    new_slots = pool.alloc(len(tokens) - matched)
    all_slots = locked + new_slots

    # ... prefill + decode happen here ...

    cache.insert(tokens, all_slots)                   # tree takes the new part
    if locked:
        cache.unlock(pool, locked)                    # release the read lock
    pool.decref(new_slots)                            # tree now owns them
    return matched


def run_demo(num_slots: int = 128, prompts=None):
    pool = MemoryPool(1, num_slots, 1, 1, "cpu", torch.float32)
    cache = RadixCache(pool)

    prompts = prompts or [
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 7, 8],
        [1, 2, 3, 4, 5, 6, 9],
        [10, 11, 12],
    ]
    prompts = [[int(t) for t in p] for p in prompts]

    for i, tokens in enumerate(prompts):
        hit = _serve(cache, pool, tokens)
        print(f"\nrequest {i}: tokens={tokens}")
        print(f"  prefix cache hit: {hit}/{len(tokens)} tokens "
              f"(prefill only {len(tokens) - hit})")
        print("  radix tree:")
        for line in cache.pretty().splitlines():
            print("    " + line)

    st = cache.stats()
    print("\n--- stats ---")
    print(f"  cached tokens : {st['cached_tokens']}")
    print(f"  hit rate      : {st['hit_rate'] * 100:.0f}% "
          f"({st['hit_tokens']}/{st['query_tokens']} prompt tokens)")
    print(f"  pool          : {st['pool_used']}/{st['pool_total']} slots")

    print("\n--- eviction (pool pressure) ---")
    freed = cache.evict(pool.num_slots)
    print(f"  freed {freed} token slots, {pool.available} now available")
    print("  radix tree:")
    for line in cache.pretty().splitlines():
        print("    " + line)
