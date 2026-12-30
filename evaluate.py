"""Score the trained transformer on the 10,000 test images and draw the figures in the README."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from vit import data
from vit.attention import attention_rollout
from vit.checkpoint import load_model

ROOT = Path(__file__).parent
RUNS = {
    "short-full": ("Full transformer", "#257de0"),
    "short-cnn": ("CNN of the same size", "#f47230"),
    "short-no-augmentation": ("No augmentation", "#00b894"),
    "short-no-positions": ("No positions", "#f2a600"),
}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0b2f5c"])


@torch.no_grad()
def predict(model, images: torch.Tensor) -> torch.Tensor:
    return torch.cat([model(data.normalize(batch)).softmax(1) for batch in images.split(500)])


def score(probabilities: torch.Tensor, labels: torch.Tensor) -> dict:
    correct = probabilities.argmax(1) == labels
    accuracy = correct.float().mean().item()
    confusion = torch.zeros(10, 10, dtype=torch.long)
    confusion.index_put_((labels, probabilities.argmax(1)), torch.tensor(1), accumulate=True)
    mistakes = confusion.clone().fill_diagonal_(0)
    worst = mistakes.flatten().topk(5)
    return {
        "test_images": len(labels),
        "test_accuracy": round(accuracy, 4),
        # 95% range from the number of test images alone; a different training seed would add to it.
        "plus_or_minus": round(1.96 * math.sqrt(accuracy * (1 - accuracy) / len(labels)), 4),
        "top_2_accuracy": round((probabilities.topk(2).indices == labels[:, None]).any(1).float().mean().item(), 4),
        "accuracy_by_class": {
            name: round((confusion[i, i] / confusion[i].sum()).item(), 4) for i, name in enumerate(data.CLASSES)
        },
        "most_common_mistakes": [
            {"photo_of": data.CLASSES[i // 10], "called": data.CLASSES[i % 10], "times": count}
            for i, count in zip(worst.indices.tolist(), worst.values.tolist())
        ],
        "confusion": confusion.tolist(),
    }


def style(axes) -> None:
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#cccccc")
    axes.tick_params(colors="#666666", length=0)


def draw_comparison(path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 4.5), dpi=150)
    ends = []
    for run, (label, color) in RUNS.items():
        with open(ROOT / "runs" / run / "history.csv") as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in rows]
        accuracy = [100 * float(row["validation_accuracy"]) for row in rows]
        axes.plot(epochs, accuracy, color=color, linewidth=2)
        ends.append((accuracy[-1], epochs[-1], label, color))
    lowest_free = -math.inf
    for accuracy, epoch, label, color in sorted(ends):
        height = max(accuracy, lowest_free)  # nudge labels up when two lines end close together
        lowest_free = height + 2.6
        axes.plot(epoch + 0.35, height, "o", color=color, markersize=6, clip_on=False)
        axes.text(epoch + 0.6, height, f"{label} {accuracy:.1f}%", va="center", color="#191919", fontsize=9)
    axes.set_xlim(right=epochs[-1])
    axes.set_title("Validation accuracy (%) during 15 epochs of training", loc="left", fontsize=11, color="#191919")
    axes.set_xlabel("Epoch", color="#666666")
    axes.grid(axis="y", color="#eeeeee")
    axes.set_axisbelow(True)
    style(axes)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def draw_confusion(confusion: list[list[int]], path: Path) -> None:
    shares = np.array(confusion) / np.sum(confusion, axis=1, keepdims=True) * 100
    figure, axes = plt.subplots(figsize=(7, 6), dpi=150)
    axes.imshow(shares, cmap=BLUES, vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if shares[i, j] >= 0.95:
                axes.text(
                    j,
                    i,
                    f"{shares[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if shares[i, j] > 45 else "#191919",
                )
    axes.set_xticks(range(10), data.CLASSES, rotation=45, ha="right")
    axes.set_yticks(range(10), data.CLASSES)
    axes.set_title("Of each true class (row), % given each answer (column)", loc="left", fontsize=11, color="#191919")
    axes.set_xlabel("Model's answer", color="#666666")
    axes.set_ylabel("True class", color="#666666")
    style(axes)
    axes.spines["bottom"].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


@torch.no_grad()
def draw_attention(model, images: torch.Tensor, labels: torch.Tensor, path: Path) -> None:
    """The first test image of each class, so the examples are not hand-picked."""
    figure, grid = plt.subplots(4, 5, figsize=(9, 8), dpi=150)
    for label in range(10):
        image = images[labels == label][:1]
        logits, attention = model(data.normalize(image), return_attention=True)
        heat = attention_rollout([weights[0] for weights in attention], model.config.grid_size)
        photo, overlay = grid[label // 5 * 2, label % 5], grid[label // 5 * 2 + 1, label % 5]
        pixels = image[0].permute(1, 2, 0).numpy()
        photo.imshow(pixels)
        overlay.imshow(pixels)
        overlay.imshow(heat, cmap="inferno", alpha=0.6, extent=(-0.5, 31.5, 31.5, -0.5), interpolation="bilinear")
        answer = data.CLASSES[logits.argmax()]
        right = answer == data.CLASSES[label]
        photo.set_title(f"{data.CLASSES[label]}\n{'✓' if right else '✗'} said {answer}", fontsize=9, color="#191919")
        photo.axis("off")
        overlay.axis("off")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def save_samples(images: torch.Tensor, labels: torch.Tensor, folder: Path) -> None:
    """Keep the first two test photos of each class for the demo app."""
    folder.mkdir(exist_ok=True)
    for label, name in enumerate(data.CLASSES):
        for i, image in enumerate(images[labels == label][:2], start=1):
            Image.fromarray(image.permute(1, 2, 0).numpy()).save(folder / f"{name}-{i}.png")


def main() -> None:
    model = load_model()
    images, labels = data.load("test")
    results = {"model": score(predict(model, images), labels), "comparison_runs": {}}
    for run in RUNS:
        summary = json.loads((ROOT / "runs" / run / "summary.json").read_text())
        keys = ("parameters", "epochs", "train_accuracy", "validation_accuracy", "minutes")
        results["comparison_runs"][run] = {key: summary[key] for key in keys}

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    draw_comparison(ROOT / "docs" / "comparison.png")
    draw_confusion(results["model"]["confusion"], ROOT / "docs" / "confusion.png")
    draw_attention(model, images, labels, ROOT / "docs" / "attention.png")
    save_samples(images, labels, ROOT / "samples")
    print(json.dumps({k: v for k, v in results["model"].items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
