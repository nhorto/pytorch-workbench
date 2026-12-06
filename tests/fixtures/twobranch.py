import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoBranch(nn.Module):
    """Two conv branches over the same input, concatenated along channels."""

    def __init__(self):
        super().__init__()
        self.a1 = nn.Conv2d(1, 8, 3, padding=1)
        self.a2 = nn.Conv2d(8, 8, 3, padding=1)
        self.b1 = nn.Conv2d(1, 8, 5, padding=2)
        self.b2 = nn.Conv2d(8, 8, 1)
        self.fc = nn.Linear(16 * 14 * 14, 10)

    def forward(self, x):  # x: [1, 28, 28]
        a = F.relu(self.a2(F.relu(self.a1(x))))  # [8, 28, 28]
        b = F.relu(self.b2(F.relu(self.b1(x))))  # [8, 28, 28]
        x = torch.cat([a, b], dim=1)  # [16, 28, 28]
        x = F.max_pool2d(x, 2)  # [16, 14, 14]
        x = torch.flatten(x, 1)  # [3136]
        return self.fc(x)  # [10]
