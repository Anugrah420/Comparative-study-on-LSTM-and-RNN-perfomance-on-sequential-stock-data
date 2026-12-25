import torch
import torch.nn as nn
from models.base import ExposureHead


class LSTMNet(nn.Module):
    """2-layer LSTM with forget-gate bias initialized to +1.0 and layer-0 gate inspection."""

    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.LSTM(
            input_size, hidden_size, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        for name, param in self.rnn.named_parameters():
            if "bias_ih" in name or "bias_hh" in name:
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)
        self.out_head = ExposureHead(hidden_size, dropout)

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        out, _ = self.rnn(x)
        exp, ret = self.out_head(out[:, -1, :])
        if return_gates:
            return exp, ret, self._inspect_forget_gate(x)
        return exp, ret

    @torch.no_grad()
    def _inspect_forget_gate(self, x: torch.Tensor):
        w_ih, w_hh = self.rnn.weight_ih_l0, self.rnn.weight_hh_l0
        b_ih, b_hh = self.rnn.bias_ih_l0, self.rnn.bias_hh_l0
        hs, (bsz, seq_len, _) = self.hidden_size, x.shape
        h = torch.zeros(bsz, hs, device=x.device)
        c = torch.zeros(bsz, hs, device=x.device)
        f_vals = []
        for t in range(seq_len):
            gates = x[:, t, :] @ w_ih.T + b_ih + h @ w_hh.T + b_hh
            i, f, g, o = gates.chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            f_vals.append(torch.sigmoid(f).mean(dim=1))
        return {"forget_mean": torch.stack(f_vals, dim=1).mean(dim=1), "cell_norm": c.norm(dim=1)}
