"""Datasets, transforms and data loaders (MNIST, Fashion-MNIST, CIFAR-10)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetInfo:
    cls: type
    img_size: int
    in_channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    classes: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        return len(self.classes)


DATASETS: dict[str, DatasetInfo] = {
    "mnist": DatasetInfo(
        datasets.MNIST, 28, 1, (0.1307,), (0.3081,), tuple(str(i) for i in range(10))
    ),
    "fashion_mnist": DatasetInfo(
        datasets.FashionMNIST, 28, 1, (0.2860,), (0.3530,),
        ("T-shirt", "Trouser", "Pullover", "Dress", "Coat",
         "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"),
    ),
    "cifar10": DatasetInfo(
        datasets.CIFAR10, 32, 3, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616),
        ("airplane", "automobile", "bird", "cat", "deer",
         "dog", "frog", "horse", "ship", "truck"),
    ),
}


def get_dataset_info(name: str) -> DatasetInfo:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {', '.join(DATASETS)}.")
    return DATASETS[name]


def build_transforms(name: str, train: bool, augment: str = "none") -> transforms.Compose:
    """Return the preprocessing pipeline.

    ``augment`` is one of ``none``, ``basic`` (geometric jitter) or ``strong``
    (basic + TrivialAugment + RandomErasing, useful when training ViT on CIFAR-10,
    since without convolution's built-in biases ViT needs more data or more
    augmentation).
    """
    info = get_dataset_info(name)
    normalize = transforms.Normalize(info.mean, info.std)
    if not train or augment == "none":
        return transforms.Compose([transforms.ToTensor(), normalize])

    if name == "mnist":  # no flips: a mirrored digit is a different symbol
        geometric = [transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))]
    elif name == "fashion_mnist":
        geometric = [transforms.RandomCrop(28, padding=2), transforms.RandomHorizontalFlip()]
    else:
        geometric = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]

    if augment == "basic":
        return transforms.Compose([*geometric, transforms.ToTensor(), normalize])
    if augment == "strong":
        return transforms.Compose([
            *geometric,
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.25),
        ])
    raise ValueError(f"Unknown augment level '{augment}'.")


def get_datasets(name: str, data_dir: str = "data", val_split: float = 0.1, augment: str = "none", seed: int = 42):
    """Return (train, val, test) datasets. The validation set is held out from the
    official training split and never sees training-time augmentation."""
    info = get_dataset_info(name)
    train_full = info.cls(data_dir, train=True, download=True, transform=build_transforms(name, True, augment))
    eval_full = info.cls(data_dir, train=True, download=True, transform=build_transforms(name, False))
    test = info.cls(data_dir, train=False, download=True, transform=build_transforms(name, False))

    n_val = int(len(train_full) * val_split)
    perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed)).tolist()
    train = Subset(train_full, perm[n_val:])
    val = Subset(eval_full, perm[:n_val])
    return train, val, test


def get_dataloaders(
    name: str,
    data_dir: str = "data",
    batch_size: int = 128,
    val_split: float = 0.1,
    augment: str = "none",
    num_workers: int = 2,
    seed: int = 42,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = get_datasets(name, data_dir, val_split, augment, seed)
    common = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(seed), **common,
    )
    val_loader = DataLoader(val, batch_size=batch_size * 2, shuffle=False, **common)
    test_loader = DataLoader(test, batch_size=batch_size * 2, shuffle=False, **common)
    return train_loader, val_loader, test_loader
