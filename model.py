"""Shared convolutional features with one classifier per task."""

from torch import nn


class SignNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (24, 48, 96):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten())
        self.sign = nn.Linear(96 * 9, 43)
        self.occlusion = nn.Linear(96 * 9, 1)

    def forward(self, images):
        features = self.features(images)
        return self.sign(features), self.occlusion(features).squeeze(1)
