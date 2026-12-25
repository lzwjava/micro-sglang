"""Fork / join / select: branch a prompt, sample N continuations, pick one.

    python examples/fork_join.py --model Qwen/Qwen2.5-0.5B-Instruct

All branches share the same token prefix, so the KV of the branch point is
computed once and shared by every branch (their prompts differ only after it).
"""
from __future__ import annotations

import argparse
import os
import sys
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micro_sglang import AsyncLLMEngine, EngineArgs


async def main(args):
    engine = AsyncLLMEngine(EngineArgs(
        model=args.model, device=args.device,
        max_total_tokens=args.max_total_tokens,
    ))

    from micro_sglang.frontend import Stream

    prompt = Stream(engine)
    prompt += "Give one short name for a programming language about caching:"

    branches = prompt.fork(args.branches)
    await asyncio.gather(*[
        b.gen(f"name{i}", max_tokens=8, temperature=1.0, top_p=0.95, stop="\n")
        for i, b in enumerate(branches)
    ])

    for i, b in enumerate(branches):
        print(f"branch {i}: {b[f'name{i}'].strip()!r}")

    prompt.join(branches)
    print(f"\njoined text:\n{prompt.text}")

    st = engine.stats()
    print(f"\nradix cache: {st['hit_tokens']}/{st['query_tokens']} prompt tokens reused, "
          f"pool_used={st['pool_used']}/{st['pool_total']} slots")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-total-tokens", type=int, default=0)
    p.add_argument("--branches", type=int, default=3)
    asyncio.run(main(p.parse_args()))
