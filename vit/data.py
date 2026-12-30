"""Download CIFAR-10, keep it as arrays, and make augmented batches."""

import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image

URL = "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz"
SHA256 = "637c5814e11aefcb6ee76d5f59c67ddc8de7f5b5077502a195b0833d1e3e4441"
CACHE = Path(__file__).parent.parent / "data" / "cifar10.npz"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
VALIDATION_SIZE = 5_000

# Average and spread of each color channel over the training images.
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def download(cache: Path = CACHE) -> Path:
    """Fetch the images once (135 MB) and store them as arrays, which load much faster than 60,000 PNGs."""
    if cache.exists():
        return cache
    print("Downloading CIFAR-10 (135 MB)...")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise RuntimeError("The CIFAR-10 download is damaged or has changed. Try again.")

    images, labels, names = ({"train": [], "test": []} for _ in range(3))
    with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
        # Read in archive order: jumping around inside a compressed file means unpacking it again each time.
        for member in archive:
            if not member.name.endswith(".png"):
                continue
            _, split, label, _ = member.name.split("/")  # cifar10/train/bird/2429.png
            image = Image.open(io.BytesIO(archive.extractfile(member).read())).convert("RGB")
            images[split].append(np.asarray(image))
            labels[split].append(CLASSES.index(label))
            names[split].append(member.name)

    # Sort by file name, so the order (and the train/validation split) is the same on every computer.
    arrays = {}
    for split in ("train", "test"):
        order = np.argsort(names[split])
        arrays[f"{split}_images"] = np.stack(images[split])[order]
        arrays[f"{split}_labels"] = np.array(labels[split])[order]

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **arrays)
    return cache


def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images, labels) for "train", "validation" or "test". Images are uint8, shape (count, 3, 32, 32)."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unknown split: {split}")
    source = "test" if split == "test" else "train"
    with np.load(download()) as arrays:
        images = torch.from_numpy(arrays[f"{source}_images"]).permute(0, 3, 1, 2)
        labels = torch.from_numpy(arrays[f"{source}_labels"]).long()
    if split == "test":
        return images, labels

    # The same shuffle every time, so validation images never leak into training.
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
    chosen = order[:VALIDATION_SIZE] if split == "validation" else order[VALIDATION_SIZE:]
    return images[chosen], labels[chosen]


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Turn 0-255 pixels into numbers centered on zero."""
    return (images.float() / 255 - MEAN.to(images.device)) / STD.to(images.device)


def random_crop_and_flip(images: torch.Tensor, padding: int = 4) -> torch.Tensor:
    """Shift each image by up to `padding` pixels and mirror half of them."""
    count, _, height, width = images.shape
    padded = torch.nn.functional.pad(images, [padding] * 4)
    top = torch.randint(0, 2 * padding + 1, (count, 1))
    left = torch.randint(0, 2 * padding + 1, (count, 1))
    rows = top + torch.arange(height)
    columns = left + torch.arange(width)
    flip = torch.rand(count) < 0.5
    columns[flip] = columns[flip].flip(1)
    picked = padded[torch.arange(count)[:, None, None], :, rows[:, :, None], columns[:, None, :]]
    return picked.permute(0, 3, 1, 2)


def cutmix(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Paste one rectangle from a shuffled copy of the batch over every image.

    Returns the images, the labels of the pasted parts, and the share of each image that is still the original.
    """
    _, _, height, width = images.shape
    order = torch.randperm(len(images))
    side = (1 - torch.rand(1).item()) ** 0.5
    center_y, center_x = torch.randint(height, (1,)).item(), torch.randint(width, (1,)).item()
    half_h, half_w = int(height * side / 2), int(width * side / 2)
    top, bottom = max(center_y - half_h, 0), min(center_y + half_h, height)
    left, right = max(center_x - half_w, 0), min(center_x + half_w, width)

    mixed = images.clone()
    mixed[:, :, top:bottom, left:right] = images[order, :, top:bottom, left:right]
    kept = 1 - (bottom - top) * (right - left) / (height * width)
    return mixed, labels[order], kept
