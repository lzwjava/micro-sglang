"""micro-sglang: a minimal SGLang.

Implements the two ideas that make SGLang SGLang, in as little code as possible:

  * **RadixAttention** — every served prompt's KV cache stays in a token pool
    indexed by a radix tree, so any request (or any later ``gen()`` call in a
    program) reuses its longest cached prefix instead of re-prefilling it.
  * **Cache-aware continuous batching** — prefill of new requests and decode of
    running requests are mixed every step, and requests are ordered by how much
    of their prompt is already cached.

On top of that: an OpenAI-compatible HTTP API with SSE streaming, and a tiny
SGLang-style frontend DSL (``gen`` / ``fork`` / ``join``) for writing LLM
programs that reuse prefixes automatically.
"""

__version__ = "0.1.0"

from .config import EngineArgs, ModelConfig  # noqa: F401
from .engine import AsyncLLMEngine, LLMEngine  # noqa: F401
from .radix_cache import RadixCache, TreeNode  # noqa: F401
from .sampler import SamplingParams  # noqa: F401

__all__ = [
    "EngineArgs",
    "ModelConfig",
    "LLMEngine",
    "AsyncLLMEngine",
    "SamplingParams",
    "RadixCache",
    "TreeNode",
]
