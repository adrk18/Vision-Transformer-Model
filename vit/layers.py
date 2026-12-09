"""Building blocks used inside the Transformer encoder, written from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization (Ba et al., 2016).

    Normalizes each token over its feature dimension, then applies a learnable
    per-feature scale (gamma) and shift (beta):

        y = (x - mean) / sqrt(var + eps) * gamma + beta

    Unlike BatchNorm it does not depend on the other samples in the batch, which
    makes it a good fit for sequences of tokens. Matches ``torch.nn.LayerNorm``.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # gamma
        self.bias = nn.Parameter(torch.zeros(dim))  # beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.weight + self.bias


class MLP(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Dropout -> Linear -> Dropout.

    Applied to every token independently. The paper's encoder uses a hidden size
    of 4x the embedding dimension; smaller ratios work well on small datasets.
    """

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class DropPath(nn.Module):
    """Stochastic depth (Huang et al., 2016).

    During training, each sample's residual branch is dropped with probability
    ``drop_prob`` and the survivors are rescaled by 1 / (1 - drop_prob), so the
    expected output is unchanged. At evaluation time this is the identity.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # one coin flip per sample
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask / keep_prob
