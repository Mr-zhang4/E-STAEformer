import torch
import torch.nn as nn

class LastValueBaseline(nn.Module):
    """Repeat the last observed traffic value. Expects RAW x6 (B,T,N,6)."""

    def __init__(self, out_len: int = 12):
        super().__init__()
        self.out_len = out_len

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        last = x6[:, -1, :, 0:1]  # traffic
        return last.unsqueeze(1).repeat(1, self.out_len, 1, 1)

class MLPBaseline(nn.Module):
    """MLP on flattened history. Input H(B,T,N,D) -> Output Y(B,To,N,1)."""

    def __init__(self, d_model: int = 64, in_len: int = 12, out_len: int = 12, hidden: int = 256):
        super().__init__()
        self.in_len = in_len
        self.out_len = out_len
        self.mlp = nn.Sequential(
            nn.Linear(in_len * d_model, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_len),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, N, D = h.shape
        x = h.permute(0, 2, 1, 3).reshape(B * N, T * D)
        y = self.mlp(x)  # (B*N,out_len)
        return y.reshape(B, N, self.out_len, 1).permute(0, 2, 1, 3)

