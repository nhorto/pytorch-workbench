import torch.nn as nn
import torch.nn.functional as F


class RGBNet(nn.Module):
    """A small CIFAR-style CNN: 3-channel 32×32 input."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):  # x: [3, 32, 32]
        x = F.relu(self.bn1(self.conv1(x)))  # [32, 32, 32]
        x = F.max_pool2d(x, 2)  # [32, 16, 16]
        x = F.relu(self.conv2(x))  # [64, 16, 16]
        x = self.pool(x).flatten(1)  # [64]
        return self.fc(x)  # [10]
