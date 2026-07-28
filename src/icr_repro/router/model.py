from __future__ import annotations

import math

import torch
import torch.nn as nn


class ICRRouter(nn.Module):
    def __init__(self, encoder_dim: int, num_layers: int, num_heads: int, rank: int, hidden_dim: int = 1024):
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.rank = rank
        self.alpha = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers * rank),
        )
        self.gamma = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_layers * num_heads),
        )

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.tanh(self.alpha(embeddings)).view(-1, self.num_layers, self.rank)
        gamma = torch.sigmoid(self.gamma(embeddings)).view(-1, self.num_layers, self.num_heads)
        return alpha, gamma


def active_late_layers(num_hidden_layers: int) -> list[int]:
    count = math.ceil(num_hidden_layers / 3)
    return list(range(num_hidden_layers - count, num_hidden_layers))
