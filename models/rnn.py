import torch
import torch.nn as nn
from models.base import ExposureHead


class SimpleRNNNet(nn.Module):
    """2-layer Simple RNN (no gates). Supports hidden=32 or hidden=64 (--matched)."""

    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.rnn = nn.RNN(
            input_size, hidden_size, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out_head = ExposureHead(hidden_size, dropout)

    def forward(self, x: torch.Tensor):
        out, _ = self.rnn(x)
        return self.out_head(out[:, -1, :])
