"""Score heads used with precomputed states and token-level LM outputs."""

import math

import torch
from torch import nn


class ScoreLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dense = nn.Linear(width, width)
        self.LayerNorm = nn.LayerNorm(width, eps=1e-12)
        self.decoder = nn.Linear(width, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        self.decoder.bias = self.bias

    def forward(self, hidden):
        x = self.dense(hidden)
        x = x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
        return self.decoder(self.LayerNorm(x))


class ScoreLayer1(nn.Module):
    def __init__(self, state_dim, projection_dim):
        super().__init__()
        self.decoder = nn.Linear(state_dim, projection_dim, bias=False)

    def forward(self, state):
        return self.decoder(state)
