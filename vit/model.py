"""A vision transformer written from basic layers: no nn.Transformer, nn.MultiheadAttention or timm.

Shape names used in the comments:
    B = images in the batch, N = tokens per image, D = numbers per token, H = attention heads
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ViTConfig:
    image_size: int = 32
    patch_size: int = 4
    channels: int = 3
    num_classes: int = 10
    dim: int = 192
    depth: int = 6
    heads: int = 3
    mlp_ratio: int = 2
    dropout: float = 0.0
    use_positions: bool = True  # turned off only for the experiment in the README

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    def to_dict(self) -> dict:
        return asdict(self)


class PatchEmbedding(nn.Module):
    """Cut the image into squares and turn each square into one vector (a "token")."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        if config.image_size % config.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_size = config.patch_size
        self.project = nn.Linear(config.channels * config.patch_size**2, config.dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = images.shape
        p = self.patch_size
        # Split height into (rows, p) and width into (columns, p), then put each patch's pixels together.
        patches = images.reshape(batch, channels, height // p, p, width // p, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5)  # B, rows, columns, channels, p, p
        patches = patches.reshape(batch, -1, channels * p * p)  # B, N, pixels per patch
        return self.project(patches)  # B, N, D


class SelfAttention(nn.Module):
    """Every token looks at every token and takes a weighted average of what it finds."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.query_key_value = nn.Linear(dim, dim * 3)
        self.output = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, dim = x.shape
        qkv = self.query_key_value(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)  # each: B, H, N, D/H

        # How well does each token's question match each other token's label?
        # Dividing by sqrt(D/H) keeps the scores small, so softmax does not put all its weight on one token.
        scores = query @ key.transpose(-2, -1) / self.head_dim**0.5  # B, H, N, N
        weights = scores.softmax(dim=-1)  # each row sums to 1

        mixed = self.dropout(weights) @ value  # B, H, N, D/H
        mixed = mixed.transpose(1, 2).reshape(batch, tokens, dim)  # join the heads again
        return self.output(mixed), weights


class TransformerBlock(nn.Module):
    """Attention moves information between tokens, then the MLP processes each token on its own."""

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.dim)
        self.attention = SelfAttention(config.dim, config.heads, config.dropout)
        self.mlp_norm = nn.LayerNorm(config.dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.dim, config.dim * config.mlp_ratio),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim * config.mlp_ratio, config.dim),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # "x +" is the residual connection: each layer only has to learn a correction to its input.
        attended, weights = self.attention(self.attention_norm(x))
        x = x + self.dropout(attended)
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x, weights


class VisionTransformer(nn.Module):
    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        self.patch_embedding = PatchEmbedding(config)
        # A learned extra token. It gathers information from the patches, and the classifier reads only this one.
        self.class_token = nn.Parameter(torch.zeros(1, 1, config.dim))
        # Attention ignores order, so each token gets a learned vector that says where it sits.
        self.positions = nn.Parameter(torch.zeros(1, config.grid_size**2 + 1, config.dim))
        self.positions.requires_grad_(config.use_positions)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.dim)
        self.classifier = nn.Linear(config.dim, config.num_classes)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        if self.config.use_positions:
            nn.init.trunc_normal_(self.positions, std=0.02)

    def forward(self, images: torch.Tensor, return_attention: bool = False):
        patches = self.patch_embedding(images)
        class_token = self.class_token.expand(len(images), -1, -1)
        x = torch.cat([class_token, patches], dim=1)
        x = x + self.positions

        attention = []
        for block in self.blocks:
            x, weights = block(x)
            if return_attention:
                attention.append(weights)

        logits = self.classifier(self.norm(x[:, 0]))
        return (logits, attention) if return_attention else logits

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
