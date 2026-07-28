from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file


def load_pids(path: str | Path, active_layers: list[int], device: torch.device | None = None) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    tensors = load_file(str(path), device="cpu")
    uq: dict[int, torch.Tensor] = {}
    uk: dict[int, torch.Tensor] = {}
    for layer in active_layers:
        q = tensors[f"uq.layer{layer}"]
        k = tensors[f"uk.layer{layer}"]
        if device is not None:
            q = q.to(device)
            k = k.to(device)
        uq[layer] = q
        uk[layer] = k
    return uq, uk
