import pytest
import torch
from torch import nn

from vit.model import PatchEmbedding, SelfAttention, VisionTransformer, ViTConfig

SMALL = ViTConfig(dim=32, depth=2, heads=4)


def test_patches_keep_each_square_of_pixels_together():
    embedding = PatchEmbedding(ViTConfig(dim=48))
    embedding.project = nn.Identity()  # look at the raw patches
    images = torch.rand(2, 3, 32, 32)
    patches = embedding(images)
    assert patches.shape == (2, 64, 48)
    # Patch 10 is row 1, column 2 of the 8 x 8 grid.
    assert torch.equal(patches[1, 10], images[1, :, 4:8, 8:12].flatten())


def test_attention_matches_pytorch():
    """The hand-written attention must give the same numbers as PyTorch's own layer with the same weights."""
    ours = SelfAttention(dim=32, heads=4)
    reference = nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(ours.query_key_value.weight)
        reference.in_proj_bias.copy_(ours.query_key_value.bias)
        reference.out_proj.weight.copy_(ours.output.weight)
        reference.out_proj.bias.copy_(ours.output.bias)
    x = torch.randn(3, 10, 32)
    expected, expected_weights = reference(x, x, x, average_attn_weights=False)
    actual, weights = ours(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(weights, expected_weights, atol=1e-5, rtol=1e-4)


def test_output_shapes_and_attention_rows_sum_to_one():
    logits, attention = VisionTransformer(SMALL)(torch.randn(2, 3, 32, 32), return_attention=True)
    assert logits.shape == (2, 10)
    assert len(attention) == 2
    assert attention[0].shape == (2, 4, 65, 65)
    torch.testing.assert_close(attention[0].sum(-1), torch.ones(2, 4, 65))


def shuffle_patches(images: torch.Tensor) -> torch.Tensor:
    """Move the 4 x 4 squares of each image around, without changing any square."""
    order = torch.randperm(64, generator=torch.Generator().manual_seed(1))
    squares = nn.functional.unfold(images, 4, stride=4)[:, :, order]
    return nn.functional.fold(squares, 32, 4, stride=4)


@pytest.mark.parametrize("use_positions", [True, False])
def test_only_positions_tell_the_model_where_patches_are(use_positions):
    torch.manual_seed(0)
    model = VisionTransformer(ViTConfig(dim=32, depth=2, heads=4, use_positions=use_positions)).eval()
    images = torch.randn(2, 3, 32, 32)
    same = torch.allclose(model(images), model(shuffle_patches(images)), atol=1e-5)
    assert same is not use_positions


def test_every_trainable_parameter_gets_a_gradient():
    torch.manual_seed(0)
    model = VisionTransformer(SMALL)
    model(torch.randn(4, 3, 32, 32)).logsumexp(1).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_it_can_memorize_a_few_images():
    torch.manual_seed(0)
    model = VisionTransformer(SMALL)
    images, labels = torch.randn(16, 3, 32, 32), torch.arange(16) % 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(60):
        loss = nn.functional.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert (model(images).argmax(1) == labels).all()


def test_bad_sizes_are_rejected():
    with pytest.raises(ValueError):
        VisionTransformer(ViTConfig(patch_size=5))
    with pytest.raises(ValueError):
        VisionTransformer(ViTConfig(dim=100, heads=3))
