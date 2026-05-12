import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    # GCN: X' = A_hat X W (A_hat normalized with self-loops).
    def __init__(self, in_channels: int, out_channels: int, A_hat: torch.Tensor):
        super().__init__()
        self.register_buffer("A_hat", A_hat)
        self.lin = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.permute(0, 3, 2, 1)               # (B,T,N,C)
        xt = torch.einsum("nm,btnc->btmc", self.A_hat, xt)
        xt = self.lin(xt)
        return xt.permute(0, 3, 2, 1)            # (B,C,N,T)

class TemporalConv(nn.Module):
    # Temporal conv with GLU gating.
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(channels, channels * 2, kernel_size=(1, kernel_size), padding=(0, padding))
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        a, b = torch.chunk(y, 2, dim=1)
        y = a * torch.sigmoid(b)
        return F.dropout(y, self.dropout, training=self.training)

class STGCNBlock(nn.Module):
    # Temporal -> Graph -> Temporal.
    def __init__(self, channels: int, A_hat: torch.Tensor, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        self.t1 = TemporalConv(channels, kernel_size, dropout)
        self.g = GraphConv(channels, channels, A_hat)
        self.t2 = TemporalConv(channels, kernel_size, dropout)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.t2(self.g(self.t1(x))))

def normalize_adj(A: torch.Tensor, add_self_loops: bool = True) -> torch.Tensor:
    if add_self_loops:
        A = A + torch.eye(A.size(0), device=A.device)
    deg = A.sum(1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    D = torch.diag(deg_inv_sqrt)
    return D @ A @ D

class STGCN(nn.Module):
    # STGCN baseline (Yu et al.-style). Requires adjacency A (N,N).
    def __init__(self, num_nodes: int, A: torch.Tensor, d_model: int = 64, out_len: int = 12,
                 blocks: int = 2, kernel_size: int = 3, dropout: float = 0.3):
        super().__init__()
        self.out_len = out_len
        A_hat = normalize_adj(A)
        self.register_buffer("A_hat", A_hat)
        self.start = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))
        self.blocks = nn.ModuleList([STGCNBlock(d_model, A_hat, kernel_size, dropout) for _ in range(blocks)])
        self.end = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(d_model, out_len, kernel_size=(1, 1)),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.start(h.permute(0, 3, 2, 1))     # (B,D,N,T)
        for blk in self.blocks:
            x = blk(x)
        y = self.end(x)
        return y[:, :, :, -1].unsqueeze(-1)

