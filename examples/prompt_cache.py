"""Measure TTFT cold vs warm for a long, repeated prompt.

    python examples/prompt_cache.py --model Qwen/Qwen2.5-0.5B-Instruct

The second request answers almost instantly: its whole prompt is already in the
radix tree (minus the one token we always re-prefill).
"""
from __future__ import annotations

import argparse
import os
import sys
import asyncio
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micro_sglang import AsyncLLMEngine, EngineArgs, SamplingParams


async def one(engine, rid, ids, max_tokens=16):
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    t0 = time.perf_counter()
    ttft = None
    n = 0
    async for o in engine.generate(rid, ids, sp):
        if o.token_id is not None:
            n += 1
            if ttft is None:
                ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    cached = engine.cached_tokens(rid)
    engine.forget_request(rid)
    return cached, ttft, total, n


async def main(args):
    engine = AsyncLLMEngine(EngineArgs(
        model=args.model, device=args.device, max_total_tokens=args.max_total_tokens,
    ))
    filler = "The quick brown fox jumps over the lazy dog. " * args.repeat
    prompt = f"{filler}\nSummarise the sentence above in three words:"
    ids = [int(x) for x in engine.tokenizer.encode(prompt, add_special_tokens=False)]
    print(f"prompt: {len(ids)} tokens")

    for i in ("cold", "warm"):
        cached, ttft, total, n = await one(engine, f"pc-{i}", ids)
        print(f"{i}: cached={cached:>6} ttft={ttft * 1e3:7.1f} ms  "
              f"total={total * 1e3:7.1f} ms  tokens={n}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-total-tokens", type=int, default=0)
    p.add_argument("--repeat", type=int, default=40)
    asyncio.run(main(p.parse_args()))
