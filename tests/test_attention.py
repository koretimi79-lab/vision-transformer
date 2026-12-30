import torch

from vit.attention import attention_map, attention_rollout


def test_map_reads_the_class_token_row():
    weights = torch.zeros(2, 5, 5)
    weights[0, 0, 3] = 1.0  # head 0 looks only at patch 3
    weights[1, 0, 1] = 1.0  # head 1 looks only at patch 1
    assert attention_map(weights, 2, head=0).tolist() == [[0, 0], [1, 0]]
    assert attention_map(weights, 2).tolist() == [[0.5, 0], [0.5, 0]]


def test_rollout_follows_information_through_two_blocks():
    first, second = torch.eye(5)[None].clone(), torch.eye(5)[None].clone()
    first[0, 2] = torch.tensor([0, 0, 0, 0, 1.0])  # block 1: patch 2 copies from patch 4
    second[0, 0] = torch.tensor([0, 0, 1.0, 0, 0])  # block 2: the class token reads patch 2
    # Half of patch 2 is still itself and half came from patch 4.
    assert attention_rollout([first, second], 2).tolist() == [[0, 0.5], [0, 0.5]]
