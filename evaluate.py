"""Evaluate a trained ViT on the held-out test set.

Writes test accuracy, per-class accuracy, a confusion matrix and a grid of
misclassified examples to results/<experiment>/.

Example:
    python evaluate.py --checkpoint checkpoints/mnist/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from vit.data import get_dataset_info, get_datasets
from vit.engine import predict
from vit.utils import get_device, load_checkpoint, save_json
from vit.visualization import plot_confusion_matrix, plot_examples, to_uint8_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained Vision Transformer.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--num-errors", type=int, default=24, help="Misclassified examples to plot.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    name = cfg["dataset"]["name"]
    info = get_dataset_info(name)
    out_dir = Path(args.results_dir) / cfg["experiment"]

    _, _, test_set = get_datasets(name, cfg["dataset"]["data_dir"])
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    preds, targets, probs = predict(model, loader, device)
    preds, targets = preds.numpy(), targets.numpy()

    k = info.num_classes
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (targets, preds), 1)
    per_class = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    acc = float((preds == targets).mean())

    metrics = {
        "dataset": name,
        "checkpoint": str(args.checkpoint),
        "test_accuracy": acc,
        "num_test_images": int(len(targets)),
        "per_class_accuracy": {c: float(a) for c, a in zip(info.classes, per_class)},
        "confusion_matrix": cm.tolist(),
    }
    save_json(metrics, out_dir / "metrics.json")
    plot_confusion_matrix(cm, info.classes, out_dir / "confusion_matrix.png",
                          title=f"ViT on {name}: test accuracy {acc:.2%}")

    wrong = np.flatnonzero(preds != targets)[: args.num_errors]
    if len(wrong):
        images = [to_uint8_image(test_set[i][0], info.mean, info.std) for i in wrong]
        titles = [f"true {info.classes[targets[i]]}\npred {info.classes[preds[i]]} "
                  f"({probs[i, preds[i]]:.0%})" for i in wrong]
        plot_examples(images, titles, out_dir / "misclassified.png")

    print(f"Test accuracy: {acc:.2%} on {len(targets):,} images")
    for c, a in zip(info.classes, per_class):
        print(f"  {c:>12s}: {a:.2%}")
    print(f"Saved metrics and figures to {out_dir}/")


if __name__ == "__main__":
    main()
