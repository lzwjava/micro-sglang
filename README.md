# micro-sglang

A minimal, from-scratch re-implementation of the core ideas behind
[SGLang](https://github.com/sgl-project/sglang) — small enough to read in one
sitting, but a real LLM serving engine you can deploy and benchmark.

Where [micro-vllm](https://github.com/lzwjava/micro-vllm) is about
**PagedAttention + continuous batching**, this project is about what SGLang
adds on top:

- **RadixAttention** — the KV cache of every prompt that was ever served stays
  in a token pool indexed by a **radix tree** (compressed trie) over token ids.
  A new request — or the next `gen()` call of an LLM program — walks the tree,
  reuses the longest matching prefix *for free*, and prefills only the
  divergent suffix. Shared prefixes are shared **memory**, not copies: token
  slots are reference counted, so 100 requests with the same 2k-token system
  prompt occupy 2k slots, not 200k.
- **Cache-aware scheduling** — requests are ordered by how much of their prompt
  is already cached (`--schedule-policy lpm`), which is SGLang's default policy.
- **A frontend DSL** — `Stream.gen / fork / join / select` for writing LLM
  programs (`@function async def prog(s): ...`) where every step reuses the KV
  of the previous one.
- **A token-slot KV pool** (not pages) with LRU eviction of cache entries.
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/completions`,
  `/v1/models`, `/health`, SSE streaming, plus SGLang's native `/generate` and a
  `/stats` endpoint exposing cache hit rate and pool usage.
- A single-file chat UI at `/` that shows **how many prompt tokens were cached**.

Live instance: <https://sglang.lzwjava.com/> (Qwen2.5-0.5B-Instruct, fp16, GTX 1080)
— the sibling of the micro-vllm demo at <https://vllm.lzwjava.com/>. The chat UI
is at `/`, the OpenAI API at `/v1`, and `/stats` shows the live radix-cache hit
rate (rendered in the header as `cache 47% · 512/24576`).

## How prefix caching works here

Every prompt token gets one slot in the KV pool. A radix tree maps token
sequences to slot ranges:

```
root
 ├── [The capital of France is] 3 tok, evictable
 │      └── [ Paris] 2 tok, evictable
 └── [The capital of Japan is] 3 tok, evictable
```

A request for `"The capital of France is Lyon"` matches 4 tokens, locks their
slots (`ref_count += 1`), prefills only `" Lyon"`, and attends over
*[gathered prefix KV] ++ [new KV]* with the causal mask applied to absolute
positions. When it finishes, its own KV is spliced into the tree and the lock
is released. Cache entries that no live request holds are LRU leaves; they are
freed when the pool runs low.

You can watch all of this without a model:

```bash
python -m micro_sglang cache
```

```
request 0: tokens=[1, 2, 3, 4, 5, 6]
  prefix cache hit: 0/6 tokens (prefill only 6)
  radix tree:
    └── [1 2 3 4 5 6] 6 tok, evictable

request 1: tokens=[1, 2, 3, 7, 8]
  prefix cache hit: 3/5 tokens (prefill only 2)
  radix tree:
    └── [1 2 3] 3 tok, evictable
        ├── [4 5 6] 3 tok, evictable
        └── [7 8] 2 tok, evictable

request 2: tokens=[1, 2, 3, 4, 5, 6, 9]
  prefix cache hit: 6/7 tokens (prefill only 1)
...
```

## Layout

```
micro_sglang/
  config.py        EngineArgs / ModelConfig (SGLang-ish flags)
  memory_pool.py   token-slot KV pool, ref counts, store/gather + masks
  radix_cache.py   RadixCache: match / insert / split / evict (RadixAttention)
  scheduler.py     Sequence + cache-aware continuous-batching scheduler
  engine.py        LLMEngine (sync) + AsyncLLMEngine (streaming loop)
  model.py         Llama/Qwen decoder running on the slot-based KV cache
  sampler.py       SamplingParams + temperature/top-k/top-p/penalty
  frontend.py      Stream: gen / fork / join / select, @function
  api_server.py    FastAPI: OpenAI-compatible + /generate + /stats
  cache_demo.py    model-free radix-tree walkthrough
  web/index.html   single-file chat UI served at /
  __main__.py      CLI (serve / generate / cache)
bench.py           prefix-cache + concurrency benchmark
tests/             radix-tree unit tests + tiny-model end-to-end tests
examples/          frontend programs (qa, fork/join, prompt_cache)
deploy/            vast.ai on-start script
```

## Install

```bash
pip install -r requirements.txt      # or: pip install -e .
```

## Run

```bash
# offline generation
python -m micro_sglang generate --model Qwen/Qwen2.5-0.5B-Instruct \
    --prompt "The capital of France is" --max-tokens 32

# OpenAI-compatible server (also serves the chat UI at /)
python -m micro_sglang serve --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain RadixAttention in two sentences."}],
    "max_tokens": 64,
    "temperature": 0.7
  }'

# SGLang's native endpoint
curl http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 16}}'
```

Send the same prompt twice and watch `usage.prompt_tokens_details.cached_tokens`
in the second response (and `cached N tok` in the chat UI):

```
first : "prompt_tokens_details": {"cached_tokens": 0}
second: "prompt_tokens_details": {"cached_tokens": 13}
```

`GET /stats` reports the live radix-cache state:

```json
{"cached_tokens": 512, "hit_tokens": 480, "query_tokens": 1024, "hit_rate": 0.47,
 "pool_used": 512, "pool_total": 65536, "running": 2, "waiting": 0}
```

## Frontend: LLM programs with free prefix reuse

```python
from micro_sglang import AsyncLLMEngine, EngineArgs
from micro_sglang.frontend import function

@function
async def haiku(s, topic):
    s += f"Write a haiku about {topic}:"
    await s.gen("haiku", max_tokens=48, temperature=0.8)
    s += " Now explain it in one sentence:"
    await s.gen("explain", max_tokens=64)     # reuses haiku + prompt tokens
    return s["haiku"], s["explain"]

engine = AsyncLLMEngine(EngineArgs(model="Qwen/Qwen2.5-0.5B-Instruct"))
haiku, explain = await haiku(engine, "prefix caching")
```

Branches are just streams that share a prefix (`fork`), run concurrently, and
are concatenated (`join`) or ranked (`select`):

```python
prompt = Stream(engine)
prompt += "Name a programming language about caching:"
branches = prompt.fork(3)
await asyncio.gather(*[b.gen(f"n{i}", max_tokens=8, temperature=1.0)
                       for i, b in enumerate(branches)])
prompt.join(branches)                          # or prompt.select(branches, score)
```

Runnable versions: `python examples/qa.py`, `python examples/fork_join.py`,
`python examples/prompt_cache.py` (cold vs warm TTFT on a repeated long prompt).

## Chat UI

`/` serves a single-file chat page (no build step, no deps). It streams over
SSE, keeps multi-turn history, and shows TTFT / tok-per-second / total time plus
the number of prompt tokens served from the radix cache. Because the UI sends
the whole conversation each turn, **every turn after the first is a prefix-cache
hit** — the same effect SGLang gets for multi-turn chat.

Theme: a vibrant aurora/gradient look with a **light + dark mode** toggle in the
header (persisted in `localStorage`, defaults to `prefers-color-scheme`; the
theme is applied in `<head>` so there is no flash on load). The header badge
polls `/stats` and reads `cache 79% · 1.2k/24.6k` — RadixAttention hit rate and
KV-pool occupancy, live.

## Deploy (vast.ai container + supervisor + Cloudflare tunnel)

The live demo runs on a single 8 GB GTX 1080 next to a 7B llama.cpp server and
the micro-vllm demo, so the KV pool is explicitly capped instead of sized from
free VRAM:

```bash
# 1. code + deps (the image already has torch in /venv/main)
git clone https://github.com/lzwjava/micro-sglang.git /workspace/micro-sglang
source /venv/main/bin/activate && uv pip install -r /workspace/micro-sglang/requirements.txt

# 2. supervised service -> http://localhost:10201/  (files in deploy/vastai/)
install -m755 deploy/vastai/microsglang.sh   /opt/supervisor-scripts/microsglang.sh
install -m644 deploy/vastai/microsglang.conf /etc/supervisor/conf.d/microsglang.conf
supervisorctl update && supervisorctl status microsglang

# 3. public hostname: sglang.lzwjava.com -> http://localhost:10201
#    a) create a remotely-managed tunnel, its ingress config and the CNAME
#       (Cloudflare API, account + zone ids as in the dashboard)
#       POST /accounts/$ACC/cfd_tunnel            {"name":"sglang","config_src":"cloudflare"}
#       PUT  /accounts/$ACC/cfd_tunnel/$TUN/configurations
#            {"config":{"ingress":[{"hostname":"sglang.lzwjava.com",
#                                    "service":"http://localhost:10201"},
#                                   {"service":"http_status:404"}]}}
#       POST /zones/$ZONE/dns_records  {CNAME sglang -> $TUN.cfargotunnel.com, proxied}
#    b) IMPORTANT: the zone has a catch-all worker route *.lzwjava.com/* that serves
#       the blog, so every proxied hostname needs an explicit passthrough route:
#       POST /zones/$ZONE/workers/routes  {"pattern":"sglang.lzwjava.com/*",
#                                        "script":"lzwjava-passthrough"}
#       (same as vllm.lzwjava.com) — without it the hostname returns the blog.
echo '<cloudflare tunnel token>' > /etc/cloudflared/sglang.token
chmod 600 /etc/cloudflared/sglang.token
install -m755 deploy/vastai/cloudflared-sglang.sh   /opt/supervisor-scripts/cloudflared-sglang.sh
install -m644 deploy/vastai/cloudflared-sglang.conf /etc/supervisor/conf.d/cloudflared-sglang.conf
supervisorctl update && supervisorctl start cloudflared-sglang
#    keep autostart=true in that unit: with autostart=false the tunnel stays
#    STOPPED across a host reboot while the sibling tunnels return, and the site
#    serves Cloudflare Error 1033 even though every service is healthy.
install -m755 deploy/vastai/cloudflared-watchdog.sh   /opt/supervisor-scripts/cloudflared-watchdog.sh
install -m644 deploy/vastai/cloudflared-watchdog.conf /etc/supervisor/conf.d/cloudflared-watchdog.conf
supervisorctl update
```

The watchdog polls each tunnel's `/ready` endpoint (metrics ports
20250/20251/20252) and restarts the tunnel after 3 consecutive failures, 60 s
apart, with a 10-minute cooldown. Worth running on a shared host: cloudflared can
sit `RUNNING` while its edge connections are gone, and supervisor's `autorestart`
never notices — which is exactly how all three demos served Error 1033 at once.

Logs: `tail -f /var/log/portal/microsglang.log`. Without a named tunnel, a
throwaway URL is available from `cloudflared tunnel --url http://localhost:10201`
(a `*.trycloudflare.com` hostname), and `ssh -L 8080:localhost:10201` works too.

```bash
curl -s localhost:10201/health     # {"status":"ok"}
curl -s localhost:10201/stats      # radix-cache hit rate + pool usage
```

## Benchmark

`bench.py` drives the synchronous engine directly (no HTTP overhead):

1. `--requests` sequential requests sharing a `--prefix-len` token prefix, with
   the radix cache **off vs on**: prompt tokens prefilled, TTFT, throughput.
2. A concurrency sweep after warming the shared prefix: N requests reuse the
   same KV slots, so the pool does not grow with N.

```bash
python bench.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --prefix-len 2048 --requests 8 --max-tokens 64 --sweep 1,2,4,8
```

```
1) 8 sequential requests sharing a 2048-token prefix
scenario                      TTFT ms  lat mean s  out tok/s  prefill tok    hit  kv slots
radix cache OFF                ...        ...          ...         16448      0%         0
radix cache ON                 ...        ...          ...          2368     86%      2368

   prompt tokens prefilled: 16448 -> 2368 (6.9x less)
```

(The exact numbers depend on your GPU; only the column layout is fixed here.)

## Deploy on vast.ai

1. Rent a GPU instance whose template has CUDA + PyTorch (an 8 GB card is
   plenty for a 0.5B model in fp16).
2. Either run things by hand:

   ```bash
   git clone https://github.com/<you>/micro-sglang && cd micro-sglang
   pip install -r requirements.txt
   python -m micro_sglang serve --model Qwen/Qwen2.5-0.5B-Instruct \
       --host 0.0.0.0 --port 8000
   ```

   or paste `deploy/vastai_onstart.sh` into the instance's **On-start script**
   field (edit `REPO`/`MODEL` first). It installs deps and starts the server
   under `nohup`, logging to `/workspace/micro-sglang.log`.

3. Reach it from your laptop through an SSH tunnel (vast.ai gives you
   `ssh -p <port> root@<host>`):

   ```bash
   cp server.example.sh server.sh       # fill in SSH_HOST / SSH_PORT
   ./server.sh                          # forwards localhost:8080 -> remote:8000
   ```

   then open <http://localhost:8080/> or point any OpenAI client at
   `http://localhost:8080/v1`.

Tuning knobs for a small GPU: `--mem-fraction-static 0.8`,
`--max-total-tokens 32768`, `--max-num-seqs 32`, `--max-num-batched-tokens 4096`.

## Tests

```bash
python tests/test_radix_cache.py   # tree/refcount/eviction logic, no model
python tests/test_engine.py        # tiny random model: matches transformers.generate,
                                   # cache hits are bit-identical, eviction is safe
```

The engine test builds a 2-layer random Llama in a temp dir, so it runs on CPU
in a few seconds and needs no network.

## Scope / simplifications vs. real SGLang

- **Gather-based attention.** A sequence's slots are gathered into a contiguous
  tensor and fed to `scaled_dot_product_attention`. Real SGLang has fused
  per-token KV kernels (no gather) and CUDA graphs.
- **No chunked prefill.** One prefill batch is admitted per step, bounded by
  `--max-num-batched-tokens` (a single long prompt may exceed it).
- **No in-batch prefix dedup.** Two requests with an identical prompt that are
  scheduled in the *same* batch each compute their own copy; sharing happens via
  the tree on later requests. (Sequential arrival / later `gen` calls hit.)
- **Token-level caching only for written KV.** One token of every fully cached
  prompt is re-prefilled to produce the first logits (same trick as SGLang).
- **Tree eviction is LRU-leaf only** (no node compaction/merging), and the
  radix tree is not persisted to disk.
- **No constrained decoding** (regex/JSON FSM), **no tensor parallelism**, **no
  quantization**, **no speculative decoding**, **no overlap scheduler**.
- **Architectures**: Llama-2/3, Qwen2/2.5/3, Mistral-class models (RMSNorm +
  SwiGLU + GQA + RoPE, optional QK-norm).

## Key knobs

| flag | meaning |
|------|---------|
| `--model` | HF model path or id |
| `--max-total-tokens` | number of token slots in the KV pool (0 = auto) |
| `--mem-fraction-static` | share of free GPU memory used for the KV pool |
| `--disable-radix-cache` | turn prefix caching off (every prompt prefilled in full) |
| `--schedule-policy` | `lpm` (longest cached prefix first) or `fcfs` |
| `--max-num-batched-tokens` | max tokens prefilled per step |
| `--max-num-seqs` | max concurrently running sequences |
| `--max-model-len` | max sequence length |
| `--device` | `cuda`, `mps` or `cpu` (falls back automatically) |
