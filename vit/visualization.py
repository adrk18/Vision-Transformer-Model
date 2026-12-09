"""Visualizations: patch tokenization, attention maps (rendered with OpenCV),
positional-embedding similarity, mean attention distance, training curves and
confusion matrices.

Figures are built with ``matplotlib.figure.Figure`` directly (no pyplot state),
so they work in scripts, background jobs and notebooks alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

# Chart palette: recessive chrome, two categorical series, one sequential and one diverging scale.
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ("#257de0", "#f47230")  # blue = train, orange = validation
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "div_red_blue", ["#a8282a", "#ec4647", "#f5a8a8", "#efefef", "#9dc8f7", "#257de0", "#0e3d7e"]
)
# Attention overlays: a perceptually uniform map (monotonic lightness), not a rainbow.
ATTENTION_COLORMAP = cv2.COLORMAP_INFERNO


# --------------------------------------------------------------------------- #
# Image helpers (OpenCV)
# --------------------------------------------------------------------------- #
def to_uint8_image(image: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Undo normalization: (C, H, W) float tensor -> (H, W, 3) uint8 RGB array."""
    img = image.detach().float().cpu()
    img = img * torch.tensor(std).view(-1, 1, 1) + torch.tensor(mean).view(-1, 1, 1)
    img = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return np.ascontiguousarray(img)


def upscale(image: np.ndarray, scale: int) -> np.ndarray:
    """Nearest-neighbour upscaling so individual pixels (and patches) stay crisp."""
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def normalize_map(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


def overlay_attention(image_rgb: np.ndarray, attn_grid: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend a (g x g) attention grid over an RGB image.

    The grid is upsampled to image resolution with bicubic interpolation
    (``cv2.resize``), colour-mapped (``cv2.applyColorMap``) and alpha-blended
    with the image (``cv2.addWeighted``).
    """
    h, w = image_rgb.shape[:2]
    heat = cv2.resize(normalize_map(attn_grid), (w, h), interpolation=cv2.INTER_CUBIC)
    heat = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat, ATTENTION_COLORMAP), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 1 - alpha, heat_rgb, alpha, 0)


def draw_patch_grid(
    image_rgb: np.ndarray, patch_px: int, color: tuple[int, int, int] = (37, 125, 224), label: bool = False
) -> np.ndarray:
    """Draw the patch grid (and optionally each patch's sequence index) with OpenCV."""
    out = image_rgb.copy()
    h, w = out.shape[:2]
    for x in range(0, w + 1, patch_px):
        x = min(x, w - 1)
        cv2.line(out, (x, 0), (x, h - 1), color, 1, cv2.LINE_AA)
    for y in range(0, h + 1, patch_px):
        y = min(y, h - 1)
        cv2.line(out, (0, y), (w - 1, y), color, 1, cv2.LINE_AA)
    if label:
        font_scale = max(0.25, patch_px / 90)
        for idx, (r, c) in enumerate((r, c) for r in range(h // patch_px) for c in range(w // patch_px)):
            org = (c * patch_px + 3, r * patch_px + int(patch_px * 0.35))
            cv2.putText(out, str(idx + 1), org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 200, 60), 1, cv2.LINE_AA)
    return out


def patch_sequence_montage(image_rgb: np.ndarray, patch_size: int, per_row: int, scale: int = 6, gap: int = 4) -> np.ndarray:
    """Lay the patches out as a 1-D sequence (wrapped into rows), the way the
    Transformer sees them: a list of 'visual words'."""
    h, w = image_rgb.shape[:2]
    patches = [
        image_rgb[r : r + patch_size, c : c + patch_size]
        for r in range(0, h, patch_size)
        for c in range(0, w, patch_size)
    ]
    tile = patch_size * scale
    rows = int(np.ceil(len(patches) / per_row))
    canvas = np.full((rows * (tile + gap) - gap, per_row * (tile + gap) - gap, 3), 255, np.uint8)
    for i, p in enumerate(patches):
        r, c = divmod(i, per_row)
        y, x = r * (tile + gap), c * (tile + gap)
        canvas[y : y + tile, x : x + tile] = upscale(p, scale)
        cv2.putText(canvas, str(i + 1), (x + 2, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 200, 60), 1, cv2.LINE_AA)
    return canvas


# --------------------------------------------------------------------------- #
# Attention analysis
# --------------------------------------------------------------------------- #
@torch.no_grad()
def attention_rollout(attentions: Sequence[torch.Tensor]) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema, 2020).

    Each layer's attention is averaged over heads, mixed with the identity to
    account for the residual connection (0.5 A + 0.5 I), re-normalized, and the
    per-layer matrices are multiplied together. The [CLS] row of the product says
    how much each input patch contributed to the final [CLS] representation.

    Args:
        attentions: One (B, heads, T, T) tensor per layer, T = N + 1.

    Returns:
        (B, N) attention from [CLS] to each patch.
    """
    result = None
    for attn in attentions:
        a = attn.float().mean(dim=1)  # (B, T, T)
        a = 0.5 * a + 0.5 * torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(dim=-1, keepdim=True)
        result = a if result is None else a @ result
    return result[:, 0, 1:]


def cls_attention(attn: torch.Tensor) -> torch.Tensor:
    """(B, heads, T, T) -> (B, heads, N): how strongly [CLS] attends to each patch."""
    return attn[:, :, 0, 1:]


@torch.no_grad()
def mean_attention_distance(attentions: Sequence[torch.Tensor], grid_size: int, patch_size: int) -> np.ndarray:
    """Average image-space distance (pixels) between each query patch and the
    patches it attends to, per layer and head: the ViT paper's Figure 7 (right),
    a rough 'receptive field size'. The [CLS] token is excluded.

    Returns:
        (layers, heads) array.
    """
    rows, cols = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
    coords = torch.stack([rows, cols], dim=-1).reshape(-1, 2).float() * patch_size
    dist = torch.cdist(coords, coords)  # (N, N) pixel distances between patch centres
    out = []
    for attn in attentions:
        a = attn[:, :, 1:, 1:].float().cpu()
        a = a / a.sum(dim=-1, keepdim=True)
        out.append((a * dist).sum(dim=-1).mean(dim=(0, 2)))  # (heads,)
    return torch.stack(out).numpy()


def uniform_attention_distance(grid_size: int, patch_size: int) -> float:
    """Mean distance if every patch attended to all patches equally (a reference line)."""
    rows, cols = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
    coords = torch.stack([rows, cols], dim=-1).reshape(-1, 2).float() * patch_size
    return torch.cdist(coords, coords).mean().item()


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _image_axis(ax, image: np.ndarray, title: str | None = None, fontsize: int = 9) -> None:
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fontsize, color=INK)


def _save(fig: Figure, save_path: str | Path | None) -> Figure:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", facecolor="white", dpi=fig.dpi)
    return fig


def plot_training_curves(history: dict, save_path: str | Path | None = None, title: str | None = None) -> Figure:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig = Figure(figsize=(11, 4), dpi=150, layout="constrained")
    axes = fig.subplots(1, 2)
    panels = [("loss", "Cross-entropy loss", 1.0), ("acc", "Accuracy (%)", 100.0)]
    for ax, (key, ylabel, scale) in zip(axes, panels):
        for color, split, name in zip(SERIES, ("train", "val"), ("Train", "Validation")):
            ax.plot(epochs, np.asarray(history[f"{split}_{key}"]) * scale, color=color, lw=2, label=name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        _style(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    best = int(np.argmax(history["val_acc"]))
    best_acc = history["val_acc"][best] * 100
    axes[1].plot(epochs[best], best_acc, "o", ms=8, color=SERIES[1], mec="white", mew=2, zorder=3)
    axes[1].annotate(
        f"best val {best_acc:.2f}%", (epochs[best], best_acc), xytext=(0, -18), textcoords="offset points",
        ha="center", fontsize=9, color=INK,
    )
    if title:
        fig.suptitle(title, color=INK, fontsize=12)
    return _save(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray, classes: Sequence[str], save_path: str | Path | None = None, title: str | None = None
) -> Figure:
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig = Figure(figsize=(7.5, 6.5), dpi=150, layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(cm_norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if cm_norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Fraction of true class", color=INK_2)
    cbar.ax.tick_params(colors=INK_2, labelsize=8)
    cbar.outline.set_visible(False)
    if title:
        ax.set_title(title, color=INK, fontsize=12)
    return _save(fig, save_path)


def plot_patch_tokenization(image_rgb: np.ndarray, patch_size: int, save_path: str | Path | None = None) -> Figure:
    """Original image | image cut into a patch grid | the resulting token sequence."""
    h = image_rgb.shape[0]
    grid = h // patch_size
    scale = max(1, 224 // h)
    big = upscale(image_rgb, scale)
    gridded = draw_patch_grid(big, patch_size * scale, label=True)
    montage = patch_sequence_montage(image_rgb, patch_size, per_row=grid * 2, scale=scale)

    fig = Figure(figsize=(13, 3.8), dpi=150, layout="constrained")
    axes = fig.subplots(1, 3, width_ratios=[1, 1, 2.2])
    _image_axis(axes[0], big, f"Input image ({h}x{h})", fontsize=10)
    _image_axis(axes[1], gridded, f"{grid}x{grid} grid of {patch_size}x{patch_size} patches", fontsize=10)
    _image_axis(axes[2], montage, f"Sequence of N = {grid * grid} patch tokens (+1 [CLS] token)", fontsize=10)
    return _save(fig, save_path)


def plot_attention_maps(samples: Sequence[dict], save_path: str | Path | None = None) -> Figure:
    """One column per sample; rows: input, attention rollout, last-layer [CLS] attention.

    Each sample dict holds 'image', 'rollout' and 'last' (uint8 RGB arrays) and 'title'.
    """
    n = len(samples)
    fig = Figure(figsize=(1.75 * n, 6.0), dpi=150, layout="constrained")
    axes = fig.subplots(3, n, squeeze=False)
    row_names = ["Input", "Attention\nrollout", "Last layer\n[CLS] attention"]
    for j, s in enumerate(samples):
        _image_axis(axes[0, j], s["image"], s["title"], fontsize=8)
        _image_axis(axes[1, j], s["rollout"])
        _image_axis(axes[2, j], s["last"])
    for i, name in enumerate(row_names):
        axes[i, 0].set_ylabel(name, fontsize=9, color=INK_2)
    return _save(fig, save_path)


def plot_attention_heads(
    image_rgb: np.ndarray, attentions: Sequence[torch.Tensor], grid_size: int,
    save_path: str | Path | None = None, title: str | None = None,
) -> Figure:
    """[CLS] attention of every head in every layer for a single image.

    Args:
        attentions: One (heads, T, T) tensor per layer.
    """
    layers, heads = len(attentions), attentions[0].shape[0]
    fig = Figure(figsize=(1.6 * heads + 1.6, 1.6 * layers), dpi=150, layout="constrained")
    axes = fig.subplots(layers, heads + 1, squeeze=False)
    for l, attn in enumerate(attentions):
        per_head = attn[:, 0, 1:].float().cpu().numpy()  # (heads, N)
        _image_axis(axes[l, 0], image_rgb, "Input" if l == 0 else None)
        axes[l, 0].set_ylabel(f"Layer {l + 1}", fontsize=9, color=INK_2)
        for h in range(heads):
            grid = per_head[h].reshape(grid_size, grid_size)
            _image_axis(axes[l, h + 1], overlay_attention(image_rgb, grid), f"Head {h + 1}" if l == 0 else None)
    if title:
        fig.suptitle(title, color=INK, fontsize=11)
    return _save(fig, save_path)


def plot_positional_embedding_similarity(
    pos_embed: torch.Tensor, grid_size: int, save_path: str | Path | None = None
) -> Figure:
    """Cosine similarity between the positional embedding of each patch and all
    others (the ViT paper's Figure 7, centre). Tile (r, c) shows how similar
    position (r, c) is to every other position."""
    pe = F.normalize(pos_embed.detach().float().cpu()[0, 1:], dim=-1)  # drop [CLS] -> (N, D)
    sim = (pe @ pe.T).numpy()  # (N, N)
    g, gap = grid_size, 1
    mosaic = np.full((g * (g + gap) - gap, g * (g + gap) - gap), np.nan)
    for idx in range(g * g):
        r, c = divmod(idx, g)
        y, x = r * (g + gap), c * (g + gap)
        mosaic[y : y + g, x : x + g] = sim[idx].reshape(g, g)

    cmap = DIVERGING.copy()
    cmap.set_bad("white")
    fig = Figure(figsize=(6.8, 6), dpi=150, layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(mosaic, cmap=cmap, vmin=-1, vmax=1)
    centres = [i * (g + gap) + (g - 1) / 2 for i in range(g)]
    ax.set_xticks(centres, range(1, g + 1))
    ax.set_yticks(centres, range(1, g + 1))
    ax.set_xlabel("Input patch column")
    ax.set_ylabel("Input patch row")
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Cosine similarity", color=INK_2)
    cbar.ax.tick_params(colors=INK_2, labelsize=8)
    cbar.outline.set_visible(False)
    ax.set_title("Positional embedding similarity", color=INK, fontsize=11)
    return _save(fig, save_path)


def plot_attention_distance(
    distances: np.ndarray, uniform_reference: float | None = None, save_path: str | Path | None = None
) -> Figure:
    """Mean attention distance of every head vs. layer depth (one dot per head)."""
    layers, heads = distances.shape
    fig = Figure(figsize=(6, 4), dpi=150, layout="constrained")
    ax = fig.subplots()
    x = np.repeat(np.arange(1, layers + 1), heads)
    ax.scatter(x, distances.reshape(-1), s=64, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
    if uniform_reference is not None:
        ax.axhline(uniform_reference, color=AXIS, lw=1.5, ls="--", zorder=2)
        ax.annotate("uniform attention", (layers + 0.4, uniform_reference), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(range(1, layers + 1))
    ax.set_xlim(0.5, layers + 0.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Encoder layer (network depth)")
    ax.set_ylabel("Mean attention distance (pixels)")
    _style(ax)
    ax.set_title("How far does each attention head look?", color=INK, fontsize=11)
    return _save(fig, save_path)


def plot_examples(
    images: Sequence[np.ndarray], titles: Sequence[str], save_path: str | Path | None = None, ncols: int = 8
) -> Figure:
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig = Figure(figsize=(1.6 * ncols, 1.85 * nrows), dpi=150, layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, title in zip(axes.flat, images, titles):
        _image_axis(ax, img, title, fontsize=8)
    return _save(fig, save_path)
