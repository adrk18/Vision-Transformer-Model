"""Multi-head self-attention, implemented with explicit Query / Key / Value projections."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention (Vaswani et al., 2017).

    For every head h:

        Q_h = X W_q^h,   K_h = X W_k^h,   V_h = X W_v^h
        A_h = softmax(Q_h K_h^T / sqrt(d_head))          # (N x N) attention matrix
        head_h = A_h V_h

    The heads are concatenated and mixed by an output projection W_o. Every patch
    can attend to every other patch from the first layer on: the receptive field
    is global, unlike a CNN's local kernels.

    The attention weights A are returned on request, which is what the attention
    map visualizations use. ``tests/test_vit.py`` checks that this layer matches
    ``torch.nn.MultiheadAttention`` when both share the same weights.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}.")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        # One matrix computes Q, K and V for all heads at once: (D) -> (3 * D).
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)  # W_o
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: Token sequence of shape (B, N, D).
            return_attention: Also return the attention weights.

        Returns:
            ``(out, attn)``: ``out`` has shape (B, N, D); ``attn`` has shape
            (B, heads, N, N) if requested, otherwise ``None``.
        """
        b, n, d = x.shape

        # (B, N, 3D) -> (B, N, 3, heads, d_head) -> (3, B, heads, N, d_head)
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # Similarity of every query with every key, scaled to keep softmax gradients healthy.
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = scores.softmax(dim=-1)  # each row sums to 1

        out = self.attn_drop(attn) @ v  # (B, heads, N, d_head): weighted sum of values
        out = out.transpose(1, 2).reshape(b, n, d)  # concatenate heads -> (B, N, D)
        out = self.proj_drop(self.proj(out))
        return out, (attn if return_attention else None)
