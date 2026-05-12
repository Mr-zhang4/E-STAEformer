import torch
import torch.nn as nn
import torch.nn.functional as F

def nconv(x, A):
    return torch.einsum('bcnt,nm->bcmt', (x, A))

class MixProp(nn.Module):
    # Mix-hop propagation (MTGNN).
    def __init__(self, c_in, c_out, gdep: int, alpha: float):
        super().__init__()
        self.gdep = gdep
        self.alpha = alpha
        self.mlp = nn.Conv2d((gdep + 1) * c_in, c_out, kernel_size=(1, 1))

    def forward(self, x, A):
        out = [x]
        h = x
        for _ in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * nconv(h, A)
            out.append(h)
        return self.mlp(torch.cat(out, dim=1))

class DilatedTemporal(nn.Module):
    # Dilated temporal conv (1,k).
    def __init__(self, c_in, c_out, kernel_size=2, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=(1, kernel_size), dilation=(1, dilation))

    def forward(self, x):
        return self.conv(x)

class MTGNNLayer(nn.Module):
    def __init__(self, channels, dilation, dropout, gdep, alpha):
        super().__init__()
        self.filter_conv = DilatedTemporal(channels, channels, 2, dilation)
        self.gate_conv = DilatedTemporal(channels, channels, 2, dilation)
        self.residual_conv = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        self.skip_conv = nn.Conv2d(channels, channels, kernel_size=(1, 1))
        self.mixprop = MixProp(channels, channels, gdep=gdep, alpha=alpha)
        self.dropout = dropout

    def forward(self, x, A):
        residual = x
        x = torch.tanh(self.filter_conv(x)) * torch.sigmoid(self.gate_conv(x))
        x = F.dropout(x, self.dropout, training=self.training)
        skip = self.skip_conv(x)
        x = self.mixprop(x, A)
        x = x + self.residual_conv(residual[..., -x.size(-1):])
        return x, skip

class MTGNN(nn.Module):
    # MTGNN baseline with graph learning + mix-hop propagation.
    def __init__(self, num_nodes: int, d_model: int = 64, out_len: int = 12, layers: int = 4,
                 dropout: float = 0.3, gdep: int = 2, alpha: float = 0.05, embed_dim: int = 10, topk: int = 20):
        super().__init__()
        self.out_len = out_len
        self.dropout = dropout
        self.topk = topk

        self.start_conv = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes))

        self.layers = nn.ModuleList()
        dilation = 1
        self.receptive_field = 1
        for _ in range(layers):
            self.layers.append(MTGNNLayer(d_model, dilation, dropout, gdep, alpha))
            self.receptive_field += dilation
            dilation *= 2

        self.end_conv_1 = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(d_model, out_len, kernel_size=(1, 1))

    def _learn_adj(self):
        A = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        if self.topk is not None and self.topk < A.size(1):
            _, idx = torch.topk(A, self.topk, dim=1)
            mask = torch.zeros_like(A)
            mask.scatter_(1, idx, 1.0)
            A = A * mask
            A = A / (A.sum(1, keepdim=True) + 1e-12)
        return A

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, N, D = h.shape
        x = h.permute(0, 3, 2, 1)
        if T < self.receptive_field:
            x = F.pad(x, (self.receptive_field - T, 0, 0, 0))
        x = self.start_conv(x)
        A = self._learn_adj()
        skip = None
        for layer in self.layers:
            x, s = layer(x, A)
            if skip is None:
                skip = s
            else:
                if skip.size(3) != s.size(3):
                    Tm = min(skip.size(3), s.size(3))
                    skip = skip[..., -Tm:]
                    s = s[..., -Tm:]
                skip = skip +s
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x[:, :, :, -1].unsqueeze(-1)

