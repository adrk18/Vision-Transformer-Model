"""The Vision Transformer (Dosovitskiy et al., 2021)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import TransformerEncoderBlock
from .layers import LayerNorm
from .patch_embedding import PatchEmbedding


class VisionTransformer(nn.Module):
    """ViT for image classification.

    Pipeline::

        image (B, C, H, W)
          -> patch embedding                     (B, N, D)
          -> prepend learnable [CLS] token       (B, N+1, D)
          -> add learnable positional embedding  (B, N+1, D)
          -> L x Transformer encoder block       (B, N+1, D)
          -> LayerNorm, take the [CLS] token     (B, D)
          -> MLP head (linear classifier)        (B, num_classes)
    """

    def __init__(
        self,
        img_size: int = 28,
        patch_size: int = 4,
        in_channels: int = 1,
        num_classes: int = 10,
        embed_dim: int = 64,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # 1. Image tokenization
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 2. [CLS] token: a learnable "summary" token whose final state is classified.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 3. Positional embedding: self-attention is permutation-invariant, so each
        #    position (including [CLS]) gets its own learnable vector.
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # 4. Transformer encoder. Stochastic depth grows linearly with depth.
        drop_path_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            TransformerEncoderBlock(
                embed_dim, num_heads, mlp_ratio, qkv_bias, dropout, attn_dropout, drop_path_rates[i]
            )
            for i in range(depth)
        )
        self.norm = LayerNorm(embed_dim)

        # 5. Classification head
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                # Initialize like the equivalent nn.Linear over flattened patches.
                nn.init.xavier_uniform_(m.weight.view(m.weight.shape[0], -1))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def grid_size(self) -> int:
        return self.patch_embed.grid_size

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """Image -> sequence z_0 = [x_class; x_p^1 E; ...; x_p^N E] + E_pos (Eq. 1)."""
        x = self.patch_embed(x)  # (B, N, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)  # (B, 1, D)
        x = torch.cat([cls, x], dim=1)  # (B, N+1, D)
        return self.pos_drop(x + self.pos_embed)

    def forward_features(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the encoder. Returns the normalized tokens and, optionally, each layer's attention."""
        x = self.tokenize(x)
        attentions: list[torch.Tensor] = []
        for block in self.blocks:
            x, attn = block(x, return_attention)
            if return_attention:
                attentions.append(attn)
        return self.norm(x), attentions

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        tokens, attentions = self.forward_features(x, return_attention)
        logits = self.head(tokens[:, 0])  # classify from the [CLS] token (Eq. 4)
        return (logits, attentions) if return_attention else logits


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
