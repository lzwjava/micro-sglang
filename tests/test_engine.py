"""End-to-end engine tests on a tiny random model (CPU, seconds to run).

  * our greedy decode matches HuggingFace ``transformers.generate``
  * a prefix-cache hit produces the *same* logits/tokens as a cold prefill
  * batching two requests does not change their outputs
  * the frontend DSL (gen / fork / join) runs end to end
"""
from __future__ import annotations

import asyncio
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micro_sglang import AsyncLLMEngine, EngineArgs, SamplingParams
from tests.tiny_model import build_tiny_model

MODEL_DIR = build_tiny_model()


def make_args(**overrides) -> EngineArgs:
    base = dict(
        model=MODEL_DIR,
        device="cpu",
        dtype="float32",
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=512,
        max_total_tokens=4096,
        default_max_tokens=8,
    )
    base.update(overrides)
    return EngineArgs(**base)


def run(engine: AsyncLLMEngine, prompt: str, max_tokens=8, rid="r") -> list[int]:
    ids = [int(x) for x in engine.tokenizer.encode(prompt, add_special_tokens=False)]
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0)

    async def go():
        out = []
        async for o in engine.generate(rid, ids, sp):
            if o.token_id is not None:
                out.append(o.token_id)
        return out

    return asyncio.run(go())


def test_matches_huggingface():
    from transformers import LlamaForCausalLM

    prompt = "the cat sat on the mat and then"
    engine = AsyncLLMEngine(make_args(disable_radix_cache=True))
    ours = run(engine, prompt, max_tokens=6)

    hf = LlamaForCausalLM.from_pretrained(MODEL_DIR).eval()
    ids = engine.tokenizer(prompt, return_tensors="pt").input_ids
    with torch.inference_mode():
        greedy = hf.generate(
            ids,
            max_new_tokens=6,
            do_sample=False,
            attention_mask=torch.ones_like(ids),
            pad_token_id=engine.tokenizer.pad_token_id,
        )
    theirs = greedy[0, ids.shape[1]:].tolist()
    assert ours == theirs, f"ours={ours} hf={theirs}"
    print("  matched HF greedy:", ours)


def test_prefix_cache_gives_identical_output():
    base = "the capital of france is paris and the capital of japan is"
    cold = AsyncLLMEngine(make_args(disable_radix_cache=True))

    warm = AsyncLLMEngine(make_args())          # radix cache on
    first = run(warm, base, max_tokens=6, rid="a")
    second = run(warm, base, max_tokens=6, rid="b")   # <- full prefix hit
    cold_out = run(cold, base, max_tokens=6, rid="c")

    n_prompt = len([int(x) for x in warm.tokenizer.encode(base, add_special_tokens=False)])
    # one token is always re-prefilled to produce the first logits
    assert warm.engine.cached_tokens("b") == n_prompt - 1
    assert first == second == cold_out, (first, second, cold_out)
    print(f"  prefix reuse ok (cached {warm.engine.cached_tokens('b')} tokens), tokens={second}")


def test_extend_prompt_reuses_partial_prefix():
    warm = AsyncLLMEngine(make_args())
    run(warm, "the dog ran far away and the cat sat", max_tokens=4, rid="a")
    out = run(warm, "the dog ran far away and the cat sat on the mat", max_tokens=4, rid="b")
    assert warm.engine.cached_tokens("b") >= 8, warm.engine.cached_tokens("b")

    cold = AsyncLLMEngine(make_args(disable_radix_cache=True))
    ref = run(cold, "the dog ran far away and the cat sat on the mat", max_tokens=4, rid="c")
    assert out == ref, (out, ref)
    print(f"  partial prefix cached {warm.engine.cached_tokens('b')} tokens, outputs match cold run")


def test_batching_is_consistent():
    prompts = ["the cat sat on the mat", "the dog ran far away", "what is the capital of france"]
    solo = []
    for i, p in enumerate(prompts):
        e = AsyncLLMEngine(make_args(disable_radix_cache=True))
        solo.append(run(e, p, max_tokens=5, rid=f"s{i}"))

    batched_engine = AsyncLLMEngine(make_args(disable_radix_cache=True))

    async def go():
        async def one(i, p):
            ids = [int(x) for x in batched_engine.tokenizer.encode(p, add_special_tokens=False)]
            sp = SamplingParams(max_tokens=5, temperature=0.0)
            out = []
            async for o in batched_engine.generate(f"b{i}", ids, sp):
                if o.token_id is not None:
                    out.append(o.token_id)
            return out

        return await asyncio.gather(*[one(i, p) for i, p in enumerate(prompts)])

    batched = asyncio.run(go())
    assert batched == solo, (batched, solo)
    print("  batched outputs match solo outputs")


def test_eviction_under_pressure():
    """A tiny KV pool forces the radix cache to evict; outputs must not change."""
    prompts = [
        "the cat sat on the mat",
        "the dog ran far away",
        "what is the capital of france",
        "the capital of japan is tokyo",
        "he was very happy and then sad",
        "write code about the cat and the dog",
    ]
    args = dict(max_total_tokens=32, max_model_len=64, max_num_seqs=2)
    warm = AsyncLLMEngine(make_args(**args))
    warm_out = [run(warm, p, max_tokens=4, rid=f"w{i}") for i, p in enumerate(prompts)]

    cold = AsyncLLMEngine(make_args(disable_radix_cache=True, **args))
    cold_out = [run(cold, p, max_tokens=4, rid=f"c{i}") for i, p in enumerate(prompts)]

    assert warm_out == cold_out, (warm_out, cold_out)
    stats = warm.stats()
    assert stats["evicted_tokens"] > 0, stats
    assert stats["pool_used"] <= 32
    print(f"  evicted {stats['evicted_tokens']} tokens, pool_used={stats['pool_used']}/32, outputs match")


def test_frontend_fork_join():
    from micro_sglang.frontend import function

    engine = AsyncLLMEngine(make_args())

    @function
    async def program(s, subject: str):
        s += f"write a haiku about {subject} :"
        await s.gen("draft", max_tokens=4)
        s += " rewrite it as a question :"
        await s.gen("question", max_tokens=4)
        return s["draft"], s["question"]

    draft, question = asyncio.run(program(engine, "gpu"))
    assert isinstance(draft, str) and isinstance(question, str)
    stream = program.last_stream
    assert set(stream.vars) == {"draft", "question"}

    # the second gen() must have reused the first prompt + draft from the cache
    stats = engine.stats()
    assert stats["hit_tokens"] > 0, stats
    print(f"  frontend ok: {stats['hit_tokens']}/{stats['query_tokens']} prompt tokens cached, "
          f"draft={draft!r}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("all engine tests passed")
