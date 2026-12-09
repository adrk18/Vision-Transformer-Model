"""The Transformer encoder block used by ViT."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadSelfAttention
from .layers import MLP, DropPath, LayerNorm


class TransformerEncoderBlock(nn.Module):
    """One pre-norm Transformer encoder layer (Eq. 2 and 3 of the ViT paper):

        z'_l = MSA(LN(z_{l-1})) + z_{l-1}      # attention sub-layer + residual
        z_l  = MLP(LN(z'_l))    + z'_l         # feed-forward sub-layer + residual

    LayerNorm is applied *before* each sub-layer, and each sub-layer's output is
    added back to its input. The residual path gives gradients a direct route
    through a deep stack of blocks.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, qkv_bias, attn_dropout, dropout)
        self.norm2 = LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn = self.attn(self.norm1(x), return_attention)
        x = x + self.drop_path(attn_out)  # residual connection 1
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # residual connection 2
        return x, attn
