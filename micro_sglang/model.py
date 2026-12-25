"""Minimal Llama/Qwen2/Qwen3-style decoder with slot-based (radix) KV cache.

Weights are loaded straight from ``*.safetensors`` and our own forward pass runs,
so the KV cache can be handed to the radix tree slot by slot (see
``radix_cache.py``).  Supported layout::

    embed -> [RMSNorm -> attn -> RMSNorm -> SwiGLU MLP] x N -> RMSNorm -> lm_head

which covers Llama-2/3, Qwen2/Qwen2.5/Qwen3, Mistral, etc.
"""
from __future__ import annotations

import json
import os
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import memory_pool as mp
from .config import ModelConfig


def _load_state_dict(model_path: str) -> dict:
    from safetensors.torch import load_file

    index = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shards = sorted({os.path.join(model_path, s) for s in weight_map.values()})
        state = {}
        for shard in shards:
            state.update(load_file(shard))
        return state

    candidates = [os.path.join(model_path, "model.safetensors")]
    if os.path.isdir(model_path):
        candidates += [
            os.path.join(model_path, f)
            for f in sorted(os.listdir(model_path))
            if f.endswith(".safetensors")
        ]
    for path in candidates:
        if os.path.isfile(path):
            return load_file(path)
    raise FileNotFoundError(f"No *.safetensors weights found in {model_path}")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    return torch.cat((-x[..., d // 2 :], x[..., : d // 2]), dim=-1)


def apply_rotary(q, k, cos, sin):
    """RoPE, interleaved (HF) layout.

    q, k: [batch, heads, seq, head_dim]; cos, sin: [batch, seq, head_dim // 2]
    """
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(1)
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Normalize in fp32: mean-of-squares in fp16 loses too much precision.
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        h = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)
        # Qwen3 applies a per-head RMSNorm to Q and K before RoPE.
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if qk_norm else None

    def forward(self, h, cos, sin, k_cache, v_cache, slot_table, prefix_lens, seq_lens, prefill, attn_mask):
        bsz, q_len, _ = h.shape
        q = self.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary(q, k, cos, sin)

        if prefill:
            mp.store_prefill(k_cache, v_cache, slot_table, prefix_lens, seq_lens, k, v)
            if prefix_lens.numel() > 0 and int(prefix_lens.max()) > 0:
                # Some sequence reuses a cached prefix: attend over [prefix KV] ++ [new KV].
                k_att, v_att = mp.gather_slots(k_cache, v_cache, slot_table)
            else:
                # Pure prefill: the freshly computed K/V *is* the full sequence.
                k_att, v_att = k, v
        else:
            mp.store_decode(k_cache, v_cache, slot_table, seq_lens, k, v)
            k_att, v_att = mp.gather_slots(k_cache, v_cache, slot_table)

        if self.n_rep > 1:
            k_att = k_att.repeat_interleave(self.n_rep, dim=1)
            v_att = v_att.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, qkv_bias, qk_norm)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, h, cos, sin, k_cache, v_cache, slot_table, prefix_lens, seq_lens, prefill, attn_mask):
        h = h + self.self_attn(
            self.input_layernorm(h), cos, sin,
            k_cache, v_cache, slot_table, prefix_lens, seq_lens, prefill, attn_mask,
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class LlamaStyleModel(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg, qkv_bias, qk_norm) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids, cos, sin, k_caches, v_caches, slot_table, prefix_lens, seq_lens, prefill, attn_mask):
        h = self.embed_tokens(input_ids)
        for layer, kc, vc in zip(self.layers, k_caches, v_caches):
            h = layer(h, cos, sin, kc, vc, slot_table, prefix_lens, seq_lens, prefill, attn_mask)
        return self.norm(h)


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig, qkv_bias: bool, qk_norm: bool = False):
        super().__init__()
        self.cfg = cfg
        self.model = LlamaStyleModel(cfg, qkv_bias, qk_norm)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids, cos, sin, k_caches, v_caches, slot_table, prefix_lens, seq_lens, prefill, attn_mask):
        h = self.model(input_ids, cos, sin, k_caches, v_caches, slot_table, prefix_lens, seq_lens, prefill, attn_mask)
        return F.linear(h, self.lm_head.weight)   # possibly tied to embed_tokens


class ModelRunner:
    """Owns the weights, the RoPE cache, and the prefill/decode forward pass."""

    def __init__(self, cfg: ModelConfig, device: str):
        self.cfg = cfg
        self.device = device
        self.dtype = cfg.resolve_dtype()

        state_dict = _load_state_dict(cfg.model)
        keys = set(state_dict.keys())
        qkv_bias = any(".q_proj.bias" in k for k in keys)
        qk_norm = any(".q_norm.weight" in k for k in keys)
        cfg.qkv_bias = qkv_bias

        self.model = CausalLM(cfg, qkv_bias, qk_norm)
        if cfg.tie_word_embeddings and "lm_head.weight" not in keys:
            self.model.lm_head.weight = self.model.model.embed_tokens.weight

        state_dict = {k: v.to(self.dtype) for k, v in state_dict.items()}
        self.model.to(device=device, dtype=self.dtype)

        model_keys = set(self.model.state_dict().keys())
        missing = model_keys - keys
        unexpected = keys - model_keys
        if cfg.tie_word_embeddings:
            missing.discard("lm_head.weight")
        if missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch: missing={sorted(missing)[:8]}, "
                f"unexpected={sorted(unexpected)[:8]}"
            )
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        self._build_rope_cache(cfg)
        self._pool = None

    def _build_rope_cache(self, cfg: ModelConfig):
        dim = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        freqs = torch.outer(torch.arange(cfg.max_model_len, dtype=torch.float32), inv_freq)
        self._cos = freqs.cos().to(self.device, self.dtype)
        self._sin = freqs.sin().to(self.device, self.dtype)

    def set_pool(self, pool):
        self._pool = pool

    @torch.inference_mode()
    def forward(self, input_ids, positions, slot_table, prefix_lens, seq_lens, prefill):
        k_caches: List[torch.Tensor] = []
        v_caches: List[torch.Tensor] = []
        for kc, vc in self._pool.per_layer():
            k_caches.append(kc)
            v_caches.append(vc)
        cos = self._cos[positions]
        sin = self._sin[positions]

        # One mask per step, shared by every layer (cheaper than rebuilding it 24x).
        total = slot_table.size(1)
        if prefill:
            attn_mask = mp.make_prefill_mask(prefix_lens, seq_lens, total, input_ids.size(1))
        else:
            attn_mask = mp.make_decode_mask(seq_lens, total)
        return self.model(
            input_ids, cos, sin, k_caches, v_caches, slot_table, prefix_lens, seq_lens,
            prefill, attn_mask,
        )
