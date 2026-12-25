"""Configuration dataclasses for micro-sglang."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional


def resolve_model_path(model_id: str) -> str:
    """Resolve a model id to a local directory (cache first, then download)."""
    if os.path.isfile(os.path.join(model_id, "config.json")):
        return model_id
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise FileNotFoundError(
            f"'{model_id}' is not a local model directory and huggingface_hub is "
            "not installed to download it. Pass a local path or install "
            "huggingface_hub (pip install huggingface_hub)."
        ) from e
    try:
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return snapshot_download(model_id)


@dataclass
class ModelConfig:
    """Resolved model configuration (architecture + derived sizes)."""

    model: str
    dtype: str = "auto"          # "auto" | "float16" | "bfloat16" | "float32"
    max_model_len: int = 32768

    # ---- derived from config.json ----
    hidden_size: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    num_hidden_layers: int = 0
    intermediate_size: int = 0
    vocab_size: int = 0
    head_dim: int = 0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    qkv_bias: bool = False
    model_type: str = ""

    def resolve_dtype(self):
        import torch

        if self.dtype == "auto":
            if torch.cuda.is_available():
                self.dtype = "bfloat16"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.dtype = "float16"
            else:
                self.dtype = "float32"
        return getattr(torch, self.dtype)

    def bytes_per_slot(self) -> int:
        """KV bytes for one token across every layer (K and V)."""
        return (
            2 * self.num_hidden_layers * self.num_key_value_heads
            * self.head_dim * self.resolve_dtype().itemsize
        )

    def load(self) -> "ModelConfig":
        self.model = resolve_model_path(self.model)
        path = os.path.join(self.model, "config.json")
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.hidden_size = int(cfg["hidden_size"])
        self.num_attention_heads = int(cfg["num_attention_heads"])
        self.num_key_value_heads = int(cfg.get("num_key_value_heads", self.num_attention_heads))
        self.num_hidden_layers = int(cfg["num_hidden_layers"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.vocab_size = int(cfg["vocab_size"])
        # Qwen3 may specify head_dim explicitly, different from hidden // heads.
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
        self.model_type = str(cfg.get("model_type", ""))
        self.max_model_len = min(
            self.max_model_len, int(cfg.get("max_position_embeddings", self.max_model_len))
        )
        return self


@dataclass
class EngineArgs:
    """CLI / engine arguments (a tiny subset of SGLang's ServerArgs)."""

    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer: Optional[str] = None
    dtype: str = "auto"
    max_model_len: int = 32768
    max_num_batched_tokens: int = 8192      # tokens prefilled per step
    max_num_seqs: int = 64                  # concurrent sequences
    max_total_tokens: int = 0               # 0 => derive from free memory
    mem_fraction_static: float = 0.85       # share of free memory for the KV pool
    disable_radix_cache: bool = False       # turn prefix caching off
    schedule_policy: str = "lpm"            # "lpm" (cache-aware) | "fcfs"
    device: str = "cuda"                    # falls back to cpu / mps
    # server
    host: str = "127.0.0.1"
    port: int = 8000
    served_model_name: Optional[str] = None
    # misc
    default_max_tokens: int = 16

    def to_model_config(self) -> ModelConfig:
        return ModelConfig(
            model=self.model,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
        ).load()
