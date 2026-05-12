import torch
import torch.nn as nn
import torch.nn.functional as F


def row_normalize(A: torch.Tensor) -> torch.Tensor:
    d = A.sum(1)
    d_inv = torch.pow(d, -1)
    d_inv[torch.isinf(d_inv)] = 0.0
    return torch.diag(d_inv) @ A


def nconv(x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    # x: (B,C,N)
    return torch.einsum('bcn,nm->bcm', x, A)


class AdaptiveGraphConv(nn.Module):
    """Adaptive graph convolution used in AGCRN.

    A is learned from node embeddings:
      A = softmax(relu(E1 E2))
    Then do K-step diffusion with shared projection.
    """

    def __init__(self, c_in: int, c_out: int, embed_dim: int = 10, K: int = 2):
        super().__init__()
        self.K = K
        self.proj = nn.Conv1d((K + 1) * c_in, c_out, kernel_size=1)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor, nodevec1: torch.Tensor, nodevec2: torch.Tensor) -> torch.Tensor:
        # x: (B,C,N)
        A = torch.softmax(F.relu(torch.mm(nodevec1, nodevec2)), dim=1)  # (N,N)
        A = row_normalize(A)
        outs = [x]
        xk = x
        for _ in range(self.K):
            xk = nconv(xk, A)
            outs.append(xk)
        z = torch.cat(outs, dim=1)
        return self.proj(z)


class AGCRNCell(nn.Module):
    """AGCRN recurrent cell."""

    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int = 10, K: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gate_conv = AdaptiveGraphConv(input_dim + hidden_dim, 2 * hidden_dim, embed_dim=embed_dim, K=K)
        self.cand_conv = AdaptiveGraphConv(input_dim + hidden_dim, hidden_dim, embed_dim=embed_dim, K=K)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, nodevec1: torch.Tensor, nodevec2: torch.Tensor) -> torch.Tensor:
        # x_t: (B,N,input_dim), h_prev: (B,N,hidden)
        x = x_t.permute(0, 2, 1)
        h = h_prev.permute(0, 2, 1)
        xh = torch.cat([x, h], dim=1)

        gates = torch.sigmoid(self.gate_conv(xh, nodevec1, nodevec2))
        r, u = torch.chunk(gates, 2, dim=1)

        rh = r * h
        xrh = torch.cat([x, rh], dim=1)
        c = torch.tanh(self.cand_conv(xrh, nodevec1, nodevec2))

        h_t = (1 - u) * h + u * c
        return h_t.permute(0, 2, 1)


class AGCRN(nn.Module):
    """AGCRN baseline (Adaptive Graph Convolutional Recurrent Network).

    Plug-in interface:
      input h: (B,T,N,d_model)
      output y: (B,out_len,N,1)

    Decoder: multi-horizon projection from final hidden state.
    """

    def __init__(
        self,
        num_nodes: int,
        d_model: int = 64,
        hidden: int = 64,
        out_len: int = 12,
        embed_dim: int = 10,
        K: int = 2,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_len = out_len
        self.hidden = hidden
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes))

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_dim = d_model if i == 0 else hidden
            self.cells.append(AGCRNCell(in_dim, hidden, embed_dim=embed_dim, K=K))

        self.proj = nn.Linear(hidden, out_len)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, N, D = h.shape
        hs = [torch.zeros(B, N, self.hidden, device=h.device) for _ in range(self.num_layers)]

        for t in range(T):
            x_t = h[:, t]
            for l, cell in enumerate(self.cells):
                hs[l] = cell(x_t, hs[l], self.nodevec1, self.nodevec2)
                if self.dropout > 0 and self.training:
                    hs[l] = F.dropout(hs[l], p=self.dropout, training=True)
                x_t = hs[l]

        y = self.proj(hs[-1])  # (B,N,out_len)
        return y.permute(0, 2, 1).unsqueeze(-1)

