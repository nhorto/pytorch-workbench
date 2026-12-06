# %% [markdown]
# A notebook-style model file (percent format). Only definitions run inside the workbench.

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision  # optional; this pattern must keep working
except ImportError:
    torchvision = None


def flat_size(channels, side):
    return channels * side * side


FLAT = flat_size(32, 6)  # a call, but Net needs FLAT, so it runs
UNUSED = flat_size(1, 1)  # a call nothing needs: skipped


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)
        self.fc1 = nn.Linear(FLAT, 10)

    def forward(self, x):          # x: [1, 28, 28]
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        return self.fc1(x)


# %% training cell: must never run when the workbench inspects this file
model = Net()
raise SystemExit("the training cell ran")

# %%
for epoch in range(10**9):
    pass

# %%
print(model)

if __name__ == "__main__":
    raise SystemExit("main ran")
