"""A tiny SGLang-style frontend: ``gen`` / ``fork`` / ``join`` / ``select``.

In SGLang you write a Python function with interleaved ``gen`` calls and the
compiler turns it into a prompt graph; shared prefixes across the calls become
radix-tree nodes, so the KV cache is computed once and reused.

This is the runtime version of that idea: a ``Stream`` accumulates text/tokens,
every ``gen`` submits the stream's tokens as a prompt, and because the engine
matches prompts against the radix tree, the *second* ``gen`` in a program only
prefills the text you appended since the first one.

    @function
    async def haiku(s, topic):
        s += f"Write a haiku about {topic}:"
        await s.gen("haiku", max_tokens=48, stop="\\n\\n")
        s += " Now explain it in one sentence:"
        await s.gen("explain", max_tokens=64)   # reuses the haiku + prompt tokens
        return s["haiku"], s["explain"]
"""
from __future__ import annotations

import functools
import itertools
from typing import Dict, Iterable, List

from .sampler import SamplingParams

_counter = itertools.count(1)


class Stream:
    """A growing token/text sequence that ``gen`` calls extend in place."""

    def __init__(self, engine, text: str = "", rid: str | None = None):
        self.engine = engine
        self.rid = rid or f"prog-{next(_counter)}"
        self.tokens: List[int] = []
        self.text: str = ""
        self.vars: Dict[str, str] = {}
        self.base_len = 0        # token offset where this fork started
        self._gen_count = 0
        if text:
            self += text

    # ------------------------------------------------------------- text / tokens

    def __iadd__(self, text: str) -> "Stream":
        self.tokens.extend(int(t) for t in self.engine.tokenizer.encode(text, add_special_tokens=False))
        self.text += text
        return self

    def __getitem__(self, name: str) -> str:
        return self.vars[name]

    def __repr__(self) -> str:
        return f"Stream({self.text!r}, {len(self.tokens)} tokens)"

    # --------------------------------------------------------------------- gen

    async def gen(
        self,
        name: str | None = None,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        stop: str | List[str] | None = None,
        stop_token_ids: List[int] | None = None,
    ) -> str:
        """Generate a continuation of the stream and append it in place."""
        sp = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=[stop] if isinstance(stop, str) else stop,
            stop_token_ids=stop_token_ids,
        )
        rid = f"{self.rid}-{self._gen_count}"
        self._gen_count += 1

        new_ids: List[int] = []
        async for out in self.engine.generate(rid, list(self.tokens), sp):
            if out.token_id is not None:
                new_ids.append(out.token_id)
        self.engine.forget_request(rid)

        chunk = self.engine.tokenizer.decode(new_ids, skip_special_tokens=True)
        self.tokens.extend(new_ids)
        self.text += chunk
        if name is not None:
            self.vars[name] = chunk
        return chunk

    # ----------------------------------------------------------- fork / join

    def fork(self, n: int = 2) -> List["Stream"]:
        """Branch into ``n`` independent continuations of the same prefix.

        The children share ``self.tokens`` (so their prompt is already cached by
        the radix tree) but keep their own text/vars; ``text`` starts empty so
        that ``join`` concatenates only the branch outputs.
        """
        children = []
        for _ in range(n):
            child = Stream(self.engine, rid=f"{self.rid}-fork{next(_counter)}")
            child.tokens = list(self.tokens)
            child.base_len = len(self.tokens)
            children.append(child)
        return children

    def join(self, branches: Iterable["Stream"]) -> "Stream":
        """Append every branch's generated tokens and text to this stream."""
        for b in branches:
            self.tokens.extend(b.tokens[b.base_len:])
            self.text += b.text
            self.vars.update(b.vars)
        return self

    def select(self, branches: Iterable["Stream"], score) -> "Stream":
        """Continue from the best-scoring branch (``score`` maps Stream -> float)."""
        best = max(branches, key=score)
        self.tokens = list(best.tokens)
        self.text = best.text
        self.vars = dict(best.vars)
        return self


def function(fn):
    """Turn ``async def prog(s: Stream, ...)`` into ``async def prog(engine, ...)``."""

    @functools.wraps(fn)
    async def wrapper(engine, *args, **kwargs):
        stream = Stream(engine)
        result = await fn(stream, *args, **kwargs)
        wrapper.last_stream = stream
        return result

    wrapper.last_stream = None
    return wrapper
