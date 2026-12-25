"""Multi-step program: two ``gen`` calls, the second reuses the first's prefix.

    python examples/qa.py --model Qwen/Qwen2.5-0.5B-Instruct

The second ``gen`` sends ``prompt + answer + "Explain ..."`` to the engine.  The
radix tree already holds ``prompt + answer`` from the first call, so only the
handful of new tokens are prefilled.
"""
from __future__ import annotations

import argparse
import os
import sys
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micro_sglang import AsyncLLMEngine, EngineArgs
from micro_sglang.frontend import function


@function
async def solve(s, question: str):
    s += f"Question: {question}\nAnswer briefly:"
    await s.gen("answer", max_tokens=64, temperature=0.0, stop="\n")
    s += "\nNow explain the reasoning in one sentence:"
    await s.gen("why", max_tokens=96, temperature=0.0)
    return s["answer"], s["why"]


async def main(args):
    engine = AsyncLLMEngine(EngineArgs(
        model=args.model, device=args.device, default_max_tokens=64,
        max_total_tokens=args.max_total_tokens,
    ))
    answer, why = await solve(engine, args.question)
    print(f"\nanswer: {answer.strip()}")
    print(f"why   : {why.strip()}")
    st = engine.stats()
    print(f"\nradix cache: {st['hit_tokens']}/{st['query_tokens']} prompt tokens reused "
          f"({st['hit_rate'] * 100:.0f}%), {st['cached_tokens']} tokens cached")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-total-tokens", type=int, default=0)
    p.add_argument("--question", default="Why is the sky blue?")
    asyncio.run(main(p.parse_args()))
