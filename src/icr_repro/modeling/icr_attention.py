from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


@dataclass
class CaptureStore:
    q: dict[int, list[torch.Tensor]]
    k: dict[int, list[torch.Tensor]]

    @classmethod
    def create(cls) -> "CaptureStore":
        return cls(q={}, k={})

    def add(self, layer_idx: int, q_flat: torch.Tensor, k_flat: torch.Tensor) -> None:
        self.q.setdefault(layer_idx, []).append(q_flat.detach().to("cpu", dtype=torch.float16))
        self.k.setdefault(layer_idx, []).append(k_flat.detach().to("cpu", dtype=torch.float16))


@dataclass
class ICRContext:
    active_layers: list[int]
    uq: dict[int, torch.Tensor]
    uk: dict[int, torch.Tensor]
    alpha: torch.Tensor
    gamma: torch.Tensor
    routing_scale: float = 1.0

    def active_index(self, layer_idx: int) -> int | None:
        try:
            return self.active_layers.index(layer_idx)
        except ValueError:
            return None


def _find_attn_modules(model) -> list[nn.Module]:
    modules = []
    for module in model.modules():
        if all(hasattr(module, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")) and hasattr(module, "layer_idx"):
            modules.append(module)
    return sorted(modules, key=lambda m: int(m.layer_idx))


def patch_attention(model, capture_store: CaptureStore | None = None) -> None:
    for module in _find_attn_modules(model):
        if hasattr(module, "_icr_original_forward"):
            continue
        module._icr_original_forward = module.forward
        module.forward = types.MethodType(_icr_forward, module)
        module._icr_capture_store = capture_store


def set_capture_store(model, capture_store: CaptureStore | None) -> None:
    for module in _find_attn_modules(model):
        module._icr_capture_store = capture_store


def set_icr_context(model, context: ICRContext | None) -> None:
    model._icr_context = context


def _icr_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any | None = None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    if position_embeddings is None:
        raise RuntimeError("ICR patch requires explicit position_embeddings from the backbone.")
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    key_rep = repeat_kv(key_states, self.num_key_value_groups)
    value_rep = repeat_kv(value_states, self.num_key_value_groups)

    q_flat = query_states.transpose(1, 2).reshape(query_states.shape[0], query_states.shape[2], -1)
    k_flat = key_rep.transpose(1, 2).reshape(key_rep.shape[0], key_rep.shape[2], -1)

    store = getattr(self, "_icr_capture_store", None)
    if store is not None:
        store.add(int(self.layer_idx), q_flat[:, -1, :], k_flat[:, -1, :])

    attn_weights = torch.matmul(query_states, key_rep.transpose(2, 3)) * self.scaling
    context = getattr(getattr(self, "_modules", None), "_icr_context", None)
    # Attention modules do not own model._icr_context, so resolve via the parent
    # pointer installed below when possible.
    parent_model = getattr(self, "_icr_parent_model", None)
    if parent_model is not None:
        context = getattr(parent_model, "_icr_context", None)

    if context is not None:
        active_pos = context.active_index(int(self.layer_idx))
        if active_pos is not None:
            uq = context.uq[int(self.layer_idx)].to(device=q_flat.device, dtype=q_flat.dtype)
            uk = context.uk[int(self.layer_idx)].to(device=k_flat.device, dtype=k_flat.dtype)
            alpha = context.alpha[:, active_pos, :].to(dtype=q_flat.dtype)
            gamma = context.gamma[:, active_pos, :].to(dtype=q_flat.dtype)
            q_proj = torch.matmul(q_flat, uq)
            k_proj = torch.matmul(k_flat, uk)
            routed_q = q_proj * alpha[:, None, :]
            delta = torch.matmul(routed_q, k_proj.transpose(1, 2)) * float(context.routing_scale)
            attn_weights = attn_weights + gamma[:, :, None, None] * delta[:, None, :, :]

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights = nn.functional.dropout(
        attn_weights,
        p=0.0 if not self.training else getattr(self, "attention_dropout", 0.0),
        training=self.training,
    )
    attn_output = torch.matmul(attn_weights, value_rep)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def attach_parent_pointers(model) -> None:
    for module in _find_attn_modules(model):
        module._icr_parent_model = model
