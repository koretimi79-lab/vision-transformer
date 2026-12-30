import numpy as np
import pytest
import torch

import train
from vit import data
from vit.checkpoint import load_model


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    """Random images stand in for CIFAR-10, so the tests need no download."""
    rng = np.random.default_rng(0)
    path = tmp_path / "tiny.npz"
    np.savez(
        path,
        train_images=rng.integers(0, 256, (200, 32, 32, 3), dtype=np.uint8),
        train_labels=np.arange(200) % 10,
        test_images=rng.integers(0, 256, (20, 32, 32, 3), dtype=np.uint8),
        test_labels=np.arange(20) % 10,
    )
    monkeypatch.setattr(data, "download", lambda: path)
    monkeypatch.setattr(data, "VALIDATION_SIZE", 50)


def test_validation_images_are_not_in_training(tiny_dataset):
    train_images, _ = data.load("train")
    validation_images, _ = data.load("validation")
    assert len(train_images) == 150 and len(validation_images) == 50
    seen = {image.numpy().tobytes() for image in train_images}
    assert not any(image.numpy().tobytes() in seen for image in validation_images)


def test_crop_and_flip_match_a_simple_version():
    """Every output must be one of the 81 shifts of its own image, mirrored or not."""
    images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8)
    for original, result in zip(images, data.random_crop_and_flip(images)):
        padded = torch.nn.functional.pad(original, [4] * 4)
        crops = [padded[:, t : t + 32, l : l + 32] for t in range(9) for l in range(9)]
        assert any(torch.equal(result, crop) or torch.equal(result, crop.flip(2)) for crop in crops)


def test_cutmix_share_matches_the_pixels():
    images = torch.arange(1, 9).view(8, 1, 1, 1).expand(8, 3, 32, 32).float()  # image n is filled with n
    labels = torch.arange(1, 9)
    for seed in range(20):
        torch.manual_seed(seed)
        mixed, other_labels, kept = data.cutmix(images, labels)
        for i in range(8):
            if other_labels[i] == labels[i]:
                continue
            assert (mixed[i] == labels[i]).float().mean().item() == pytest.approx(kept)
            assert (mixed[i] == other_labels[i]).float().mean().item() == pytest.approx(1 - kept)


def test_learning_rate_rises_then_falls():
    rates = [train.learning_rate(step, 100, 10, 1.0) for step in range(100)]
    assert rates.index(max(rates)) in (9, 10)
    assert rates[0] == pytest.approx(0.1)
    assert rates[-1] < 0.001


@pytest.mark.parametrize("extra", [[], ["--no-positions"], ["--no-augmentation"], ["--cnn"]])
def test_training_runs_and_the_saved_model_loads(tiny_dataset, tmp_path, monkeypatch, extra):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    args = train.parse_args(["--name", "t", "--epochs", "1", "--batch-size", "50", "--device", "cpu", *extra])
    summary = train.train(args)
    assert summary["epochs"] == 1
    if "--cnn" not in extra:
        model = load_model(tmp_path / "t" / "model.pt")
        images, labels = data.load("validation")
        _, accuracy = train.evaluate(model, images, labels, "cpu")
        assert accuracy == pytest.approx(summary["validation_accuracy"], abs=0.021)
