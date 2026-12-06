"""A tiny token classifier with two forward() inputs: token ids and a padding mask.

`mask` is True for real tokens and False for padding; padded positions get no attention
weight. `temperature` is optional and has no shape, so it is left to its default.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 50


class MaskedPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, 32)
        self.norm = nn.LayerNorm(32)
        self.score = nn.Linear(32, 1)
        self.fc = nn.Linear(32, 64)
        self.head = nn.Linear(64, 4)

    def forward(self, x, mask, temperature=None):  # x: [16] long, mask: [16] bool
        h = self.norm(self.tok(x))  # [16, 32]
        s = self.score(h).squeeze(-1)  # [16]
        if temperature is not None:
            s = s / temperature
        s = s.masked_fill(~mask, float("-inf"))  # [16]
        w = F.softmax(s, dim=-1)  # [16]
        h = (w.unsqueeze(-1) * h).sum(1)  # [32]
        h = F.relu(self.fc(h))  # [64]
        return self.head(h)  # [4]
