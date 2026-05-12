import torch
import torch.nn as nn

class TemporalBlock(nn.Module):
    """Standard TCN block: dilated conv + causal crop + residual."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = out[..., : x.size(-1)]   # causal crop
        out = self.relu(out)
        out = self.conv2(out)
        out = out[..., : x.size(-1)]   # causal crop
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNSeq(nn.Module):
    """Standard TCN for multivariate sequences. Input (B,T,D) -> Output (B,To,1)."""

    def __init__(self, d_model: int = 64, out_len: int = 12, num_layers: int = 4, kernel_size: int = 3):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(TemporalBlock(d_model, d_model, kernel_size, dilation=2 ** i))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(d_model, out_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)         # (B,D,T)
        z = self.tcn(x)               # (B,D,T)
        y = self.fc(z[:, :, -1])      # (B,To)
        return y.unsqueeze(-1)        # (B,To,1)

