import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(32 * 6 * 6, 10)

    def forward(self, x):          # x: [1, 28, 28]
        x = F.relu(self.conv1(x))  # [16, 28, 28]
        x = F.max_pool2d(x, 2)     # [16, 14, 14]
        x = F.relu(self.conv2(x))  # [32, 12, 12]
        x = F.max_pool2d(x, 2)     # [32, 6, 6]
        x = torch.flatten(x, 1)    # [1152]
        x = self.dropout(x)
        x = self.fc1(x)            # [10]
        return x
