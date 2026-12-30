"""Save and load trained transformers."""

from pathlib import Path

import torch

from vit.model import VisionTransformer, ViTConfig

BEST_MODEL = Path(__file__).parent.parent / "models" / "vit.pt"


def save_model(model: VisionTransformer, path: Path = BEST_MODEL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config.to_dict(), "weights": model.state_dict()}, path)


def load_model(path: Path = BEST_MODEL) -> VisionTransformer:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = VisionTransformer(ViTConfig(**saved["config"]))
    model.load_state_dict(saved["weights"])
    return model.eval()
