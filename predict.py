"""Classify your own image with a trained ViT and save its attention map.

OpenCV handles the preprocessing. For digit models (MNIST) the image is
converted to the MNIST format: white digit on black, cropped to its bounding
box, fitted into a 20x20 box and centred on a 28x28 canvas by centre of mass.

Example:
    python predict.py --checkpoint checkpoints/mnist/best.pt --image my_digit.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from vit.data import get_dataset_info
from vit.utils import get_device, load_checkpoint
from vit.visualization import attention_rollout, overlay_attention, to_uint8_image, upscale


def preprocess_digit(gray: np.ndarray, size: int = 28) -> np.ndarray:
    """Turn a photo or scan of a handwritten digit into an MNIST-style image."""
    if gray.mean() > 127:  # dark ink on light paper -> invert to white-on-black
        gray = 255 - gray
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    points = cv2.findNonZero(mask)
    if points is not None:
        x, y, w, h = cv2.boundingRect(points)
        gray = gray[y : y + h, x : x + w]

    h, w = gray.shape
    s = 20.0 / max(h, w)
    gray = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), np.uint8)
    h, w = gray.shape
    top, left = (size - h) // 2, (size - w) // 2
    canvas[top : top + h, left : left + w] = gray

    m = cv2.moments(canvas)
    if m["m00"]:
        dx, dy = size / 2 - m["m10"] / m["m00"], size / 2 - m["m01"] / m["m00"]
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, dx], [0, 1, dy]]), (size, size))
    return canvas


def load_image(path: str, dataset: str) -> np.ndarray:
    """Read an image with OpenCV and return it in the dataset's format (H, W, C), uint8."""
    info = get_dataset_info(dataset)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return prepare_image(img, dataset)


def prepare_image(img: np.ndarray, dataset: str) -> np.ndarray:
    """Convert an OpenCV image (grayscale, BGR or BGRA) to the dataset's format: (H, W, C) uint8."""
    info = get_dataset_info(dataset)
    if img.ndim == 3 and img.shape[2] == 4:  # composite transparent PNGs onto white
        alpha = img[..., 3:].astype(np.float32) / 255.0
        img = (img[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    if info.in_channels == 1:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if dataset == "mnist":
            gray = preprocess_digit(gray, info.img_size)
        else:
            if gray.mean() > 127:  # Fashion-MNIST items are light on a black background
                gray = 255 - gray
            gray = cv2.resize(gray, (info.img_size, info.img_size), interpolation=cv2.INTER_AREA)
        return gray[..., None]

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (info.img_size, info.img_size), interpolation=cv2.INTER_AREA)


def to_model_input(img: np.ndarray, dataset: str) -> torch.Tensor:
    """(H, W, C) uint8 image -> normalized (1, C, H, W) float tensor."""
    info = get_dataset_info(dataset)
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    x = (x - torch.tensor(info.mean).view(-1, 1, 1)) / torch.tensor(info.std).view(-1, 1, 1)
    return x.unsqueeze(0)


def main() -> None:
    p = argparse.ArgumentParser(description="Classify an image with a trained ViT.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--output", help="Where to save the attention overlay (default: <image>_attention.png).")
    args = p.parse_args()

    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    dataset = ckpt["config"]["dataset"]["name"]
    info = get_dataset_info(dataset)

    x = to_model_input(load_image(args.image, dataset), dataset)[0]

    with torch.no_grad():
        logits, attentions = model(x.unsqueeze(0).to(device), return_attention=True)
    probs = logits.softmax(dim=1)[0].cpu()
    top = probs.topk(min(args.top_k, info.num_classes))

    print(f"Prediction for {args.image}:")
    for prob, idx in zip(top.values, top.indices):
        print(f"  {info.classes[idx]:>12s}  {prob:.2%}")

    grid = model.grid_size
    display = upscale(to_uint8_image(x, info.mean, info.std), max(1, 224 // info.img_size))
    heat = overlay_attention(display, attention_rollout(attentions)[0].cpu().numpy().reshape(grid, grid))
    out = args.output or str(Path(args.image).with_name(Path(args.image).stem + "_attention.png"))
    cv2.imwrite(out, cv2.cvtColor(np.hstack([display, heat]), cv2.COLOR_RGB2BGR))
    print(f"Attention overlay saved to {out}")


if __name__ == "__main__":
    main()
