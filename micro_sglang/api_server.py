"""OpenAI-compatible HTTP API (chat + completions) plus SGLang's ``/generate``."""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import List, Optional, Union

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from .config import EngineArgs
from .engine import AsyncLLMEngine
from .sampler import SamplingParams

_WEB_DIR = Path(__file__).resolve().parent / "web"


# --------------------------------------------------------------------------- schemas

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    stream: Optional[bool] = False
    n: Optional[int] = 1
    seed: Optional[int] = None


class CompletionRequest(BaseModel):
    model: str = "default"
    prompt: Union[str, List[int], None] = None
    text: Optional[str] = None            # SGLang-style alias for prompt
    input_ids: Optional[List[int]] = None
    max_tokens: Optional[int] = None
    max_new_tokens: Optional[int] = None  # SGLang-style alias
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    stream: Optional[bool] = False
    echo: Optional[bool] = False
    n: Optional[int] = 1
    seed: Optional[int] = None


def _sampling_params(req, engine: AsyncLLMEngine) -> SamplingParams:
    max_tokens = req.max_tokens
    if max_tokens is None:
        max_tokens = getattr(req, "max_new_tokens", None)
    return SamplingParams(
        max_tokens=max_tokens if max_tokens is not None else engine.args.default_max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        repetition_penalty=req.repetition_penalty,
        stop=req.stop,
        stop_token_ids=req.stop_token_ids,
        seed=req.seed,
    )


# --------------------------------------------------------------------------- helpers

def _tokenize_chat(engine: AsyncLLMEngine, messages: List[ChatMessage]) -> List[int]:
    msgs = [{"role": m.role, "content": m.content} for m in messages]
    out = engine.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(out, Mapping):
        out = out["input_ids"]
    return [int(x) for x in out]


def _tokenize_prompt(engine: AsyncLLMEngine, req: CompletionRequest) -> List[int]:
    if req.input_ids is not None:
        return [int(x) for x in req.input_ids]
    prompt = req.prompt if req.prompt is not None else (req.text or "")
    if isinstance(prompt, list):
        return [int(x) for x in prompt]
    return [int(x) for x in engine.tokenizer.encode(prompt, add_special_tokens=False)]


def _fmt_reason(r: Optional[str]) -> str:
    return r if r in ("stop", "length") else "stop"


def _usage(prompt_ids: List[int], out_ids: List[int], cached: int) -> dict:
    return {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(out_ids),
        "total_tokens": len(prompt_ids) + len(out_ids),
        "prompt_tokens_details": {"cached_tokens": cached},
    }


# --------------------------------------------------------------------------- streaming

def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


async def _stream_chat(engine: AsyncLLMEngine, model: str, prompt_ids: List[int], sp: SamplingParams):
    rid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    prev_text, finish = "", None

    yield _sse({
        "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    })
    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
            new_text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
            delta, prev_text = new_text[len(prev_text):], new_text
            yield _sse({
                "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            })
        if o.finish_reason is not None:
            finish = o.finish_reason
    cached = engine.cached_tokens(rid)
    engine.forget_request(rid)
    yield _sse({
        "id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": _fmt_reason(finish)}],
        "usage": _usage(prompt_ids, full_ids, cached),
    })
    yield "data: [DONE]\n\n"


async def _stream_completion(engine, model, prompt_ids, sp, echo: bool):
    rid = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    full_ids: List[int] = []
    prompt_text = engine.tokenizer.decode(prompt_ids, skip_special_tokens=True) if echo else ""
    prev_text, finish = prompt_text, None

    if echo:
        yield _sse({
            "id": rid, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": prompt_text, "finish_reason": None}],
        })
    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
            gen_text = engine.tokenizer.decode(full_ids, skip_special_tokens=True)
            full_text = prompt_text + gen_text
            delta, prev_text = full_text[len(prev_text):], full_text
            yield _sse({
                "id": rid, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
            })
        if o.finish_reason is not None:
            finish = o.finish_reason
    cached = engine.cached_tokens(rid)
    engine.forget_request(rid)
    yield _sse({
        "id": rid, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": "", "finish_reason": _fmt_reason(finish)}],
        "usage": _usage(prompt_ids, full_ids, cached),
    })
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------- non-stream

async def _generate(engine, prompt_ids, sp):
    rid = f"gen-{uuid.uuid4().hex}"
    full_ids: List[int] = []
    finish = None
    async for o in engine.generate(rid, prompt_ids, sp):
        if o.token_id is not None:
            full_ids.append(o.token_id)
        if o.finish_reason is not None:
            finish = o.finish_reason
    cached = engine.cached_tokens(rid)
    engine.forget_request(rid)
    return rid, full_ids, finish, cached


async def _chat_response(engine, model, prompt_ids, sp):
    rid, out_ids, finish, cached = await _generate(engine, prompt_ids, sp)
    return {
        "id": rid, "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant",
                        "content": engine.tokenizer.decode(out_ids, skip_special_tokens=True)},
            "finish_reason": _fmt_reason(finish),
        }],
        "usage": _usage(prompt_ids, out_ids, cached),
    }


async def _completion_response(engine, model, prompt_ids, sp, echo: bool):
    rid, out_ids, finish, cached = await _generate(engine, prompt_ids, sp)
    text = engine.tokenizer.decode(out_ids, skip_special_tokens=True)
    if echo:
        text = engine.tokenizer.decode(prompt_ids, skip_special_tokens=True) + text
    return {
        "id": rid, "object": "text_completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": _fmt_reason(finish)}],
        "usage": _usage(prompt_ids, out_ids, cached),
    }


# --------------------------------------------------------------------------- app

def create_app(args: EngineArgs) -> FastAPI:
    app = FastAPI(title="micro-sglang", version="0.1.0")
    engine = AsyncLLMEngine(args)
    model = args.served_model_name or args.model

    @app.on_event("startup")
    async def _startup():
        engine.start()

    @app.get("/", include_in_schema=False)
    @app.get("/chat", include_in_schema=False)
    async def chat_ui():
        return FileResponse(_WEB_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return engine.stats()

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": model, "object": "model", "created": int(time.time()),
                      "owned_by": "micro-sglang"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        prompt_ids = _tokenize_chat(engine, req.messages)
        sp = _sampling_params(req, engine)
        if req.stream:
            return StreamingResponse(_stream_chat(engine, model, prompt_ids, sp),
                                     media_type="text/event-stream")
        return JSONResponse(await _chat_response(engine, model, prompt_ids, sp))

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_ids = _tokenize_prompt(engine, req)
        sp = _sampling_params(req, engine)
        if req.stream:
            return StreamingResponse(_stream_completion(engine, model, prompt_ids, sp, bool(req.echo)),
                                     media_type="text/event-stream")
        return JSONResponse(await _completion_response(engine, model, prompt_ids, sp, bool(req.echo)))

    @app.post("/generate")
    async def generate(req: CompletionRequest):
        """SGLang's native one-shot endpoint: {"text": ..., "sampling_params": {...}}."""
        prompt_ids = _tokenize_prompt(engine, req)
        sp = _sampling_params(req, engine)
        _, out_ids, finish, cached = await _generate(engine, prompt_ids, sp)
        return JSONResponse({
            "text": engine.tokenizer.decode(out_ids, skip_special_tokens=True),
            "meta_info": {
                "finish_reason": {"type": _fmt_reason(finish)},
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out_ids),
                "cached_tokens": cached,
            },
        })

    return app


def run_server(args: EngineArgs) -> None:
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
