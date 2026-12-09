"""Train a Vision Transformer from scratch.

Examples:
    python train.py --config configs/mnist.yaml
    python train.py --config configs/cifar10.yaml --epochs 50 --batch-size 256
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn

from vit import VisionTransformer, count_parameters
from vit.data import get_dataloaders, get_dataset_info
from vit.engine import build_optimizer, build_scheduler, evaluate, train_one_epoch
from vit.utils import get_device, load_config, save_checkpoint, save_json, set_seed
from vit.visualization import plot_training_curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Vision Transformer from scratch.")
    p.add_argument("--config", required=True, help="Path to a YAML config in configs/.")
    p.add_argument("--epochs", type=int, help="Override training.epochs.")
    p.add_argument("--batch-size", type=int, help="Override training.batch_size.")
    p.add_argument("--lr", type=float, help="Override training.lr.")
    p.add_argument("--seed", type=int, help="Override training.seed.")
    p.add_argument("--num-workers", type=int, help="Override dataset.num_workers.")
    p.add_argument("--data-dir", help="Override dataset.data_dir.")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def resolve_config(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    train_cfg, data_cfg = cfg["training"], cfg["dataset"]
    for key, value in {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed}.items():
        if value is not None:
            train_cfg[key] = value
    if args.num_workers is not None:
        data_cfg["num_workers"] = args.num_workers
    if args.data_dir is not None:
        data_cfg["data_dir"] = args.data_dir

    info = get_dataset_info(data_cfg["name"])
    cfg["model"].update(img_size=info.img_size, in_channels=info.in_channels, num_classes=info.num_classes)
    return cfg


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    exp, data_cfg, model_cfg, train_cfg = cfg["experiment"], cfg["dataset"], cfg["model"], cfg["training"]
    ckpt_dir, results_dir = Path(args.checkpoint_dir) / exp, Path(args.results_dir) / exp

    set_seed(train_cfg["seed"])
    device = get_device(args.device)

    train_loader, val_loader, test_loader = get_dataloaders(
        data_cfg["name"],
        data_dir=data_cfg["data_dir"],
        batch_size=train_cfg["batch_size"],
        val_split=data_cfg["val_split"],
        augment=data_cfg["augment"],
        num_workers=data_cfg["num_workers"],
        seed=train_cfg["seed"],
        pin_memory=device.type == "cuda",
    )

    model = VisionTransformer(**model_cfg).to(device)
    n_params = count_parameters(model)
    n_tokens = model.patch_embed.num_patches + 1
    print(f"Experiment  : {exp}")
    print(f"Device      : {device}")
    print(f"Data        : {len(train_loader.dataset):,} train / {len(val_loader.dataset):,} val / "
          f"{len(test_loader.dataset):,} test images")
    print(f"Model       : ViT  patch={model_cfg['patch_size']}  tokens={n_tokens}  dim={model_cfg['embed_dim']}  "
          f"depth={model_cfg['depth']}  heads={model_cfg['num_heads']}  params={n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg["label_smoothing"])
    optimizer = build_optimizer(model, train_cfg["lr"], train_cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=train_cfg["warmup_epochs"] * steps_per_epoch,
        total_steps=train_cfg["epochs"] * steps_per_epoch,
        min_lr_ratio=train_cfg["min_lr_ratio"],
    )

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time")}
    best_acc, best_epoch, best_state = -1.0, 0, None
    start = time.time()
    epochs = train_cfg["epochs"]
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device,
            grad_clip=train_cfg["grad_clip"], desc=f"Epoch {epoch}/{epochs}",
        )
        val_stats = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        for split, stats in (("train", train_stats), ("val", val_stats)):
            history[f"{split}_loss"].append(stats["loss"])
            history[f"{split}_acc"].append(stats["acc"])
        history["lr"].append(lr)
        history["epoch_time"].append(dt)

        improved = val_stats["acc"] > best_acc
        if improved:
            best_acc, best_epoch = val_stats["acc"], epoch
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(ckpt_dir / "best.pt", model, cfg, epoch=epoch, val_acc=best_acc)
        print(
            f"Epoch {epoch:3d}/{epochs} | train loss {train_stats['loss']:.4f} acc {train_stats['acc']:.2%} | "
            f"val loss {val_stats['loss']:.4f} acc {val_stats['acc']:.2%} | lr {lr:.2e} | {dt:5.1f}s"
            + ("  * best" if improved else ""),
            flush=True,
        )
        save_json(history, results_dir / "history.json")

    train_minutes = (time.time() - start) / 60
    save_checkpoint(ckpt_dir / "last.pt", model, cfg, epoch=epochs, val_acc=history["val_acc"][-1])

    # Final, one-time evaluation on the held-out test set with the best-validation weights.
    model.load_state_dict(best_state)
    test_stats = evaluate(model, test_loader, criterion, device)
    summary = {
        "experiment": exp,
        "dataset": data_cfg["name"],
        "parameters": n_params,
        "tokens": n_tokens,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "test_acc": test_stats["acc"],
        "test_loss": test_stats["loss"],
        "train_minutes": round(train_minutes, 2),
        "device": str(device),
        "config": cfg,
    }
    save_json(summary, results_dir / "summary.json")
    plot_training_curves(history, results_dir / "training_curves.png", title=f"ViT on {data_cfg['name']}")

    print(f"\nBest val acc {best_acc:.2%} (epoch {best_epoch}) | test acc {test_stats['acc']:.2%} | "
          f"{train_minutes:.1f} min")
    print(f"Checkpoint  : {ckpt_dir / 'best.pt'}")
    print(f"Results     : {results_dir}/")


if __name__ == "__main__":
    main()
