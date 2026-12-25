import torch
import torch.nn as nn


class ExposureHead(nn.Module):
    """Shared LayerNorm + Dropout + 2-output head [exposure_logit, pred_next_return]."""

    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 2)
        nn.init.zeros_(self.head.weight)
        self.head.bias.data[0] = 1.7
        self.head.bias.data[1] = 0.0

    def forward(self, last_hidden: torch.Tensor):
        raw = self.head(self.drop(self.norm(last_hidden)))
        return torch.sigmoid(raw[:, 0]), raw[:, 1]
