"""A plain convolutional network with about as many parameters as the transformer, for comparison only."""

from torch import nn


def build_cnn(num_classes: int = 10) -> nn.Module:
    layers = []
    channels = 3
    for width, repeats in [(64, 2), (128, 2), (256, 3)]:
        for _ in range(repeats):
            layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
            channels = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, num_classes))
