"""Build a tiny random Llama model + word-level tokenizer for CPU tests.

No network and no real weights: just enough shape to exercise the engine.
"""
from __future__ import annotations

import os
import tempfile

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

WORDS = [
    "the", "cat", "sat", "on", "mat", "a", "dog", "ran", "far", "away",
    "he", "she", "it", "was", "very", "happy", "sad", "and", "then", "again",
    "capital", "of", "france", "is", "paris", "japan", "tokyo", "germany", "berlin", "spain",
    "madrid", "italy", "rome", "what", "who", "why", "how", "when", "where", "which",
    "answer", "question", "step", "by", "example", "explain", "write", "code", "haiku", "about",
]


def build_tiny_model(out_dir: str | None = None, vocab_size: int = 0) -> str:
    words = WORDS + [f"w{i}" for i in range(64)]
    specials = ["[UNK]", "<pad>", "</s>"]
    vocab = {w: i for i, w in enumerate(words + specials)}

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.Metaspace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="<pad>",
        eos_token="</s>",
        model_max_length=512,
    )
    fast.chat_template = (
        "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant : {% endif %}"
    )

    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)

    out_dir = out_dir or tempfile.mkdtemp(prefix="micro-sglang-tiny-")
    model.save_pretrained(out_dir)
    fast.save_pretrained(out_dir)
    return out_dir


if __name__ == "__main__":
    print(build_tiny_model())
