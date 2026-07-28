from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_path: str | Path):
    tok = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    # Few-shot prompts put the query at the end. If a prompt exceeds the model
    # context, right truncation can remove the query and score only demos.
    tok.truncation_side = "left"
    return tok


def load_causal_lm_full_replica(model_path: str | Path, device: torch.device):
    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) or torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def infer_model_dims(model) -> dict[str, int]:
    cfg = model.config
    layers = getattr(cfg, "num_hidden_layers")
    hidden = getattr(cfg, "hidden_size")
    heads = getattr(cfg, "num_attention_heads")
    head_dim = hidden // heads
    return {"layers": layers, "hidden": hidden, "heads": heads, "head_dim": head_dim}
