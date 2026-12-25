"""Benchmark: what RadixAttention prefix caching actually buys you.

Everything runs through the synchronous ``LLMEngine`` so the numbers are not
polluted by HTTP/asyncio.

1. **Shared prefix, sequential arrival** — ``--requests`` requests whose prompts
   share a ``--prefix-len`` token prefix (think: the same system prompt, chat
   history, or program context) served one after another.  With the radix cache
   on, every request after the first prefills only its unique tail.
2. **Concurrency sweep after a warm-up** — the shared prefix is cached once,
   then ``N`` requests arrive together: they all reuse the *same* KV slots, so
   the pool does not grow with N, and the batch throughput scales.

Usage::

    python bench.py --model Qwen/Qwen2.5-0.5B-Instruct
    python bench.py --model models/Qwen2.5-0.5B --prefix-len 2048 --requests 32
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time

from micro_sglang.config import EngineArgs
from micro_sglang.engine import LLMEngine
from micro_sglang.sampler import SamplingParams


def make_prompts(prefix_len: int, requests: int, tail_len: int, vocab: int, seed: int = 0):
    """Synthetic prompts: one shared prefix, a unique tail per request."""
    rng = random.Random(seed)
    lo = min(100, max(vocab // 4, 1))
    hi = max(vocab - 100, lo + 1)
    shared = [rng.randrange(lo, hi) for _ in range(prefix_len)]
    return [shared + [rng.randrange(lo, hi) for _ in range(tail_len)] for _ in range(requests)]


def run_workload(engine: LLMEngine, prompts, max_tokens: int, sequential: bool = False):
    """Serve the prompts; return aggregate + per-request metrics."""
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, top_k=1)
    engine.cache.hit_tokens = engine.cache.query_tokens = 0

    t0 = time.perf_counter()
    ttft, finished, out_tokens = {}, {}, 0
    pending = list(enumerate(prompts))
    running = 0

    while pending or engine.has_unfinished():
        if pending:
            # sequential: keep exactly one request in flight
            batch = pending[:1] if sequential else pending
            if sequential and engine.has_unfinished():
                batch = []
            for i, ids in batch:
                engine.add_request(f"req-{i}", ids, sp)
                running += 1
            pending = pending[len(batch):]

        for o in engine.step():
            now = time.perf_counter() - t0
            if o.request_id not in ttft and o.token_id is not None:
                ttft[o.request_id] = now
            if o.token_id is not None:
                out_tokens += 1
            if o.finish_reason is not None:
                finished[o.request_id] = now

    wall = time.perf_counter() - t0
    total_prompt = sum(len(p) for p in prompts)
    stats = engine.cache.stats()
    return {
        "wall_s": wall,
        "requests": len(prompts),
        "prompt_tokens": total_prompt,
        "output_tokens": out_tokens,
        "ttft_mean_s": statistics.mean(ttft.values()),
        "ttft_max_s": max(ttft.values()),
        "latency_mean_s": statistics.mean(finished.values()),
        "output_tok_s": out_tokens / wall,
        "prefilled_tokens": total_prompt - engine.cache.hit_tokens,
        "cache_hit_rate": stats["hit_rate"],
        "cached_kv_tokens": engine.cache.cached_slots,
        "pool_used": engine.pool.used,
    }


def build_engine(args, disable_cache: bool, num_seqs: int) -> LLMEngine:
    return LLMEngine(EngineArgs(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=max(num_seqs, 8),
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_total_tokens=args.max_total_tokens,
        mem_fraction_static=args.mem_fraction_static,
        disable_radix_cache=disable_cache,
        schedule_policy=args.schedule_policy,
        device=args.device,
    ))


HEADER = (
    f"{'scenario':<28} {'TTFT ms':>8} {'lat mean s':>10} {'out tok/s':>10} "
    f"{'prefill tok':>12} {'hit':>6} {'kv slots':>9}"
)


def row(label: str, r: dict) -> str:
    return (
        f"{label:<28} {r['ttft_mean_s'] * 1e3:>8.1f} {r['latency_mean_s']:>10.2f} "
        f"{r['output_tok_s']:>10.1f} {r['prefilled_tokens']:>12} "
        f"{r['cache_hit_rate'] * 100:>5.0f}% {r['pool_used']:>9}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="micro-sglang prefix-cache benchmark")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--max-total-tokens", type=int, default=0)
    p.add_argument("--mem-fraction-static", type=float, default=0.85)
    p.add_argument("--schedule-policy", type=str, default="lpm", choices=["lpm", "fcfs"])
    p.add_argument("--requests", type=int, default=8, help="requests in experiment 1")
    p.add_argument("--prefix-len", type=int, default=1024, help="shared prompt prefix tokens")
    p.add_argument("--tail-len", type=int, default=32, help="unique prompt tokens per request")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--sweep", type=str, default="1,2,4,8", help="concurrency sweep ('' to skip)")
    p.add_argument("--json", type=str, default=None, help="write raw results here")
    args = p.parse_args()

    results = {}
    print(f"model={args.model} prefix={args.prefix_len} tail={args.tail_len} "
          f"max_tokens={args.max_tokens}\n")

    # ------------------------------------------------ 1) sequential shared prefix
    print(f"1) {args.requests} sequential requests sharing a {args.prefix_len}-token prefix")
    print(HEADER)
    for label, disable in (("radix cache OFF", True), ("radix cache ON", False)):
        engine = build_engine(args, disable, num_seqs=1)
        prompts = make_prompts(args.prefix_len, args.requests, args.tail_len, engine.cfg.vocab_size)
        r = run_workload(engine, prompts, args.max_tokens, sequential=True)
        results[label] = r
        print(row(label, r))
        del engine

    off, on = results["radix cache OFF"], results["radix cache ON"]
    print(f"\n   prompt tokens prefilled: {off['prefilled_tokens']} -> {on['prefilled_tokens']} "
          f"({off['prefilled_tokens'] / max(on['prefilled_tokens'], 1):.1f}x less)")
    print(f"   mean TTFT:               {off['ttft_mean_s'] * 1e3:.1f} ms -> "
          f"{on['ttft_mean_s'] * 1e3:.1f} ms "
          f"({off['ttft_mean_s'] / max(on['ttft_mean_s'], 1e-9):.2f}x)")
    print(f"   throughput:              {off['output_tok_s']:.1f} -> "
          f"{on['output_tok_s']:.1f} tok/s\n")

    # ------------------------------------------- 2) concurrency with a warm cache
    if args.sweep:
        print("2) after warming the shared prefix: N concurrent requests")
        print(HEADER)
        for n in [int(x) for x in args.sweep.split(",") if x.strip()]:
            engine = build_engine(args, disable_cache=False, num_seqs=n)

            # warm-up: cache the shared prefix once
            warm = make_prompts(args.prefix_len, 1, 0, engine.cfg.vocab_size)
            warm_sp = SamplingParams(max_tokens=1, temperature=0.0)
            engine.add_request("warm", warm[0], warm_sp)
            while engine.has_unfinished():
                engine.step()

            prompts = make_prompts(args.prefix_len, n, args.tail_len, engine.cfg.vocab_size)
            r = run_workload(engine, prompts, args.max_tokens)
            results[f"concurrency {n}"] = r
            print(row(f"{n} concurrent", r))
            del engine

        note = results.get("concurrency 8") or results.get("concurrency 1")
        if note:
            print(f"\n   note: {note['requests']} requests x {args.prefix_len} prefix tokens "
                  f"= {note['requests'] * args.prefix_len} prompt tokens, but only "
                  f"{note['cached_kv_tokens']} KV slots are cached (prefix KV is shared).")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
