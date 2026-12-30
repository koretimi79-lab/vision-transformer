"""Turn attention weights into a picture of what the class token looked at."""

import torch


def attention_map(weights: torch.Tensor, grid_size: int, head: int | None = None) -> torch.Tensor:
    """How much the class token reads from each patch in one block. Averages the heads unless one is given.

    `weights` is one block's attention for one image, shape (H, N, N). Row 0 belongs to the class token.
    """
    rows = weights[:, 0, 1:]
    row = rows.mean(0) if head is None else rows[head]
    return (row / row.sum()).reshape(grid_size, grid_size)


def attention_rollout(attention: list[torch.Tensor], grid_size: int) -> torch.Tensor:
    """Follow the attention through all blocks, from the class token back to the input patches.

    After block 1 a token is already a mix of other tokens, so one block's weights do not tell the whole story.
    Multiplying the blocks together does better. The identity matrix stands for the residual connection.
    Method: Abnar and Zuidema, "Quantifying Attention Flow in Transformers" (2020).
    """
    tokens = attention[0].shape[-1]
    combined = torch.eye(tokens)
    for weights in attention:
        step = (weights.mean(0) + torch.eye(tokens)) / 2
        combined = step @ combined
    row = combined[0, 1:]
    return (row / row.sum()).reshape(grid_size, grid_size)
