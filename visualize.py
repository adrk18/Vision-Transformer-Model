"""Interpret a trained ViT: patch tokenization, attention maps, per-head attention,
positional-embedding similarity and mean attention distance.

Example:
    python visualize.py --checkpoint checkpoints/mnist/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from vit.data import get_dataset_info, get_datasets
from vit.utils import get_device, load_checkpoint
from vit.visualization import (
    attention_rollout,
    cls_attention,
    mean_attention_distance,
    overlay_attention,
    plot_attention_distance,
    plot_attention_heads,
    plot_attention_maps,
    plot_patch_tokenization,
    plot_positional_embedding_similarity,
    to_uint8_image,
    uniform_attention_distance,
    upscale,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize what a trained ViT attends to.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--head-sample", type=int, default=0, help="Which class's example to use for the per-head figure.")
    p.add_argument("--distance-images", type=int, default=512, help="Test images used for attention distance.")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    name = cfg["dataset"]["name"]
    info = get_dataset_info(name)
    out_dir = Path(args.results_dir) / cfg["experiment"]
    grid, patch = model.grid_size, model.patch_embed.patch_size

    _, _, test_set = get_datasets(name, cfg["dataset"]["data_dir"])

    # One test example per class (the first of each), for a deterministic gallery.
    first_of_class: dict[int, int] = {}
    for idx, label in enumerate(test_set.targets):
        first_of_class.setdefault(int(label), idx)
        if len(first_of_class) == info.num_classes:
            break
    indices = [first_of_class[c] for c in sorted(first_of_class)]
    images = torch.stack([test_set[i][0] for i in indices]).to(device)
    labels = [int(test_set.targets[i]) for i in indices]

    logits, attentions = model(images, return_attention=True)
    probs = logits.softmax(dim=1).cpu()
    rollout = attention_rollout(attentions).cpu().numpy()  # (B, N)
    last = cls_attention(attentions[-1]).mean(dim=1).cpu().numpy()  # (B, N), averaged over heads

    scale = max(1, 224 // info.img_size)
    display = [upscale(to_uint8_image(img, info.mean, info.std), scale) for img in images]

    # 1. How an image becomes a sequence of tokens
    plot_patch_tokenization(to_uint8_image(images[0], info.mean, info.std), patch, out_dir / "patch_tokenization.png")

    # 2. Attention maps for one example per class
    samples = []
    for i, label in enumerate(labels):
        pred = int(probs[i].argmax())
        samples.append({
            "image": display[i],
            "rollout": overlay_attention(display[i], rollout[i].reshape(grid, grid)),
            "last": overlay_attention(display[i], last[i].reshape(grid, grid)),
            "title": f"{info.classes[label]}\npred {info.classes[pred]} ({probs[i, pred]:.0%})",
        })
    plot_attention_maps(samples, out_dir / "attention_maps.png")

    # 3. Every head in every layer for one image
    k = args.head_sample % len(indices)
    plot_attention_heads(
        display[k], [a[k] for a in attentions], grid, out_dir / "attention_heads.png",
        title=f"[CLS] attention per layer and head (class: {info.classes[labels[k]]})",
    )

    # 4. What the positional embeddings learned
    plot_positional_embedding_similarity(model.pos_embed, grid, out_dir / "positional_embedding_similarity.png")

    # 5. Mean attention distance per head vs depth, over a batch of test images
    n = min(args.distance_images, len(test_set))
    batch = torch.stack([test_set[i][0] for i in range(n)]).to(device)
    _, batch_attn = model(batch, return_attention=True)
    distances = mean_attention_distance(batch_attn, grid, patch)
    plot_attention_distance(distances, uniform_attention_distance(grid, patch), out_dir / "attention_distance.png")

    print(f"Saved figures to {out_dir}/:")
    for f in ("patch_tokenization", "attention_maps", "attention_heads",
              "positional_embedding_similarity", "attention_distance"):
        print(f"  {f}.png")


if __name__ == "__main__":
    main()
