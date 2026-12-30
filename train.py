"""Train on CIFAR-10. Example: python train.py --name main --epochs 60"""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from vit import data
from vit.checkpoint import save_model
from vit.cnn import build_cnn
from vit.model import VisionTransformer, ViTConfig

RUNS = Path(__file__).parent / "runs"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Climb in a straight line to the peak, then follow half a cosine wave down to zero."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizer(model: torch.nn.Module, weight_decay: float) -> torch.optim.Optimizer:
    """Weight decay shrinks the layer matrices, but not biases, norms, positions or the class token."""
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    skip = ("positions", "class_token")
    decay = [p for name, p in trainable if p.ndim >= 2 and name not in skip]
    no_decay = [p for name, p in trainable if p.ndim < 2 or name in skip]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=0.0)


@torch.no_grad()
def evaluate(model, images, labels, device, batch_size: int = 500, bf16: bool = False) -> tuple[float, float]:
    """Return (average loss, accuracy)."""
    model.eval()
    loss, correct = 0.0, 0
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        x, y = data.normalize(x.to(device)), y.to(device)
        with torch.autocast(device, torch.bfloat16, enabled=bf16):
            logits = model(x)
        loss += cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    return loss / len(images), correct / len(images)


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    train_images, train_labels = data.load("train")
    val_images, val_labels = data.load("validation")
    if args.limit:
        train_images, train_labels = train_images[: args.limit], train_labels[: args.limit]

    model = build_cnn() if args.cnn else VisionTransformer(ViTConfig(use_positions=not args.no_positions))
    model.to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = build_optimizer(model, args.weight_decay)
    steps_per_epoch = len(train_images) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, total_steps // 12)
    print(f"{args.name}: {parameters:,} parameters, {device}, {args.epochs} epochs")

    folder = RUNS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    history, start, step = [], time.time(), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = torch.zeros((), device=device)
        order = torch.randperm(len(train_images))
        for i in range(steps_per_epoch):
            chosen = order[i * args.batch_size : (i + 1) * args.batch_size]
            x, y = train_images[chosen], train_labels[chosen]
            other_y, kept = y, 1.0
            if not args.no_augmentation:
                x = data.random_crop_and_flip(x)
                if torch.rand(1).item() < 0.5:
                    x, other_y, kept = data.cutmix(x, y)
            x, y, other_y = data.normalize(x.to(device)), y.to(device), other_y.to(device)

            rate = learning_rate(step, total_steps, warmup_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = rate
            with torch.autocast(device, torch.bfloat16, enabled=args.bf16):
                logits = model(x)
            logits = logits.float()
            # After CutMix an image shows two classes, so the loss counts each by the area it covers.
            loss = kept * cross_entropy(logits, y, label_smoothing=0.1)
            loss = loss + (1 - kept) * cross_entropy(logits, other_y, label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.detach()
            step += 1

        val_loss, val_accuracy = evaluate(model, val_images, val_labels, device, bf16=args.bf16)
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss.item() / steps_per_epoch, 4),
            "validation_loss": round(val_loss, 4),
            "validation_accuracy": round(val_accuracy, 4),
            "minutes": round((time.time() - start) / 60, 2),
        }
        history.append(row)
        print("  ".join(f"{key} {value}" for key, value in row.items()), flush=True)
        with open(folder / "history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, row.keys())
            writer.writeheader()
            writer.writerows(history)

    # Clean training accuracy, without augmentation, shows how much the model memorized.
    _, train_accuracy = evaluate(model, train_images[:5000], train_labels[:5000], device, bf16=args.bf16)
    summary = {
        "name": args.name,
        "parameters": parameters,
        "epochs": args.epochs,
        "train_accuracy": round(train_accuracy, 4),
        "validation_accuracy": history[-1]["validation_accuracy"],
        "minutes": history[-1]["minutes"],
        "device": device,
        "machine": f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} threads",
        "settings": vars(args),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.cnn:
        save_model(model.cpu(), folder / "model.pt")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main", help="results go to runs/<name>")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best one available)")
    parser.add_argument("--bf16", action="store_true", help="16-bit math; faster on recent NVIDIA GPUs and Xeon CPUs")
    parser.add_argument("--limit", type=int, help="use only this many training images, for a quick check")
    parser.add_argument("--no-augmentation", action="store_true", help="experiment: plain training images")
    parser.add_argument("--no-positions", action="store_true", help="experiment: no position vectors")
    parser.add_argument("--cnn", action="store_true", help="experiment: train the comparison CNN instead")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
