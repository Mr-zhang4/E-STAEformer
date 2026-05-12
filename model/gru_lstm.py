import torch
import torch.nn as nn

class GRUSeq(nn.Module):
    """Standard GRU baseline (direct multi-horizon projection)."""

    def __init__(self, d_model: int = 64, hidden: int = 128, out_len: int = 12, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.out_len = out_len
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden, out_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hn = self.gru(x)       # (L,B,H)
        y = self.proj(hn[-1])     # (B,To)
        return y.unsqueeze(-1)    # (B,To,1)

class LSTMSeq(nn.Module):
    """Standard LSTM baseline (direct multi-horizon projection)."""

    def __init__(self, d_model: int = 64, hidden: int = 128, out_len: int = 12, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.out_len = out_len
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden, out_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hn, _) = self.lstm(x)
        y = self.proj(hn[-1])
        return y.unsqueeze(-1)

