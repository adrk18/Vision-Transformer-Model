"""Image tokenization: turning an image into a sequence of patch embeddings.

The ViT paper reshapes an image x ∈ R^{H×W×C} into a sequence of flattened 2D
patches x_p ∈ R^{N×(P²·C)}, where N = HW / P² is the number of patches, and maps
each patch to a D-dimensional token with a trainable linear projection E (Eq. 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split a batch of images into non-overlapping, flattened patches.

    Args:
        images: Tensor of shape (B, C, H, W).
        patch_size: Side length P of each square patch.

    Returns:
        Tensor of shape (B, N, P*P*C) with N = (H/P) * (W/P). Patches are ordered
        row-major (left-to-right, top-to-bottom), like words in a sentence, and each
        patch is flattened in (P, P, C) order.
    """
    b, c, h, w = images.shape
    p = patch_size
    if h % p or w % p:
        raise ValueError(f"Image size ({h}x{w}) must be divisible by patch size {p}.")
    x = images.reshape(b, c, h // p, p, w // p, p)  # (B, C, gh, P, gw, P)
    x = x.permute(0, 2, 4, 3, 5, 1)  # (B, gh, gw, P, P, C)
    return x.reshape(b, (h // p) * (w // p), p * p * c)


def unpatchify(patches: torch.Tensor, patch_size: int, channels: int, height: int, width: int) -> torch.Tensor:
    """Inverse of :func:`patchify`: (B, N, P*P*C) -> (B, C, H, W)."""
    b = patches.shape[0]
    p = patch_size
    x = patches.reshape(b, height // p, width // p, p, p, channels)  # (B, gh, gw, P, P, C)
    x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C, gh, P, gw, P)
    return x.reshape(b, channels, height, width)


class PatchEmbedding(nn.Module):
    """Linear projection of flattened patches (the patch embedding E of Eq. 1).

    A Conv2d with ``kernel_size = stride = patch_size`` applies the same linear map
    to every non-overlapping patch, so it is mathematically identical to
    ``nn.Linear(P*P*C, D)`` applied to the output of :func:`patchify`, but faster.
    ``tests/test_vit.py`` checks this equivalence.
    """

    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}.")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        if h != self.img_size or w != self.img_size:
            raise ValueError(f"Expected {self.img_size}x{self.img_size} input, got {h}x{w}.")
        x = self.proj(x)  # (B, D, H/P, W/P)
        x = x.flatten(2)  # (B, D, N)
        return x.transpose(1, 2)  # (B, N, D): one token per patch
