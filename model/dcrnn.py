import torch
import torch.nn as nn
import torch.nn.functional as F


def rw_normalize(adj: torch.Tensor) -> torch.Tensor:
    """Random-walk row normalization."""
    d = adj.sum(1)
    d_inv = torch.pow(d, -1)
    d_inv[torch.isinf(d_inv)] = 0.0
    return torch.diag(d_inv) @ adj


def nconv(x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Neighborhood aggregation.

    Args:
        x: (B, C, N)
        A: (N, N)
    Returns:
        (B, C, N)
    """
    return torch.einsum('bcn,nm->bcm', x, A)


class DiffusionConv1D(nn.Module):
    """Diffusion convolution used in DCRNN.

    We use K-step bidirectional diffusion (forward and backward random-walk).
    Input:  x (B, C, N)
    Output: y (B, C_out, N)
    """

    def __init__(self, c_in: int, c_out: int, K: int = 2):
        super().__init__()
        self.K = K
        self.proj = nn.Conv1d((2 * K + 1) * c_in, c_out, kernel_size=1)

    def forward(self, x: torch.Tensor, A_fwd: torch.Tensor, A_bwd: torch.Tensor) -> torch.Tensor:
        outs = [x]
        xf = x
        for _ in range(self.K):
            xf = nconv(xf, A_fwd)
            outs.append(xf)
        xb = x
        for _ in range(self.K):
            xb = nconv(xb, A_bwd)
            outs.append(xb)
        z = torch.cat(outs, dim=1)  # (B, (2K+1)*C, N)
        return self.proj(z)


class DCGRUCell(nn.Module):
    """Diffusion Convolutional GRU Cell (DCRNN-style)."""

    def __init__(self, input_dim: int, hidden_dim: int, K: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.K = K

        # gates: reset and update
        self.gate_conv = DiffusionConv1D(input_dim + hidden_dim, 2 * hidden_dim, K=K)
        # candidate
        self.cand_conv = DiffusionConv1D(input_dim + hidden_dim, hidden_dim, K=K)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, A_fwd: torch.Tensor, A_bwd: torch.Tensor) -> torch.Tensor:
        """Args:
            x_t:   (B, N, input_dim)
            h_prev:(B, N, hidden_dim)
        Returns:
            h_t:   (B, N, hidden_dim)
        """
        B, N, _ = x_t.shape
        x = x_t.permute(0, 2, 1)       # (B, input_dim, N)
        h = h_prev.permute(0, 2, 1)    # (B, hidden_dim, N)
        xh = torch.cat([x, h], dim=1)  # (B, input+hidden, N)

        gates = torch.sigmoid(self.gate_conv(xh, A_fwd, A_bwd))
        r, u = torch.chunk(gates, 2, dim=1)  # (B, hidden, N)

        rh = r * h
        xrh = torch.cat([x, rh], dim=1)
        c = torch.tanh(self.cand_conv(xrh, A_fwd, A_bwd))

        h_t = (1 - u) * h + u * c
        return h_t.permute(0, 2, 1)


class DCRNN(nn.Module):
    """DCRNN baseline (Graph Diffusion + GRU).

    This implementation is designed to plug into your current pipeline:
      input h: (B, T, N, d_model)
      output y: (B, out_len, N, 1)

    Notes:
      - We use a learned adjacency if adj is not provided (identity fallback),
        but for a proper baseline you should pass an adjacency matrix A (N,N).
      - Decoder is a simple multi-horizon projection from the final hidden state.
        (Stable, no teacher forcing needed, works with your train script.)
    """

    def __init__(
        self,
        num_nodes: int,
        A: torch.Tensor = None,
        d_model: int = 64,
        hidden: int = 64,
        out_len: int = 12,
        K: int = 2,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_len = out_len
        self.hidden = hidden
        self.num_layers = num_layers
        self.dropout = dropout

        if A is None:
            A = torch.eye(num_nodes)
        self.register_buffer("A", A)

        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_dim = d_model if i == 0 else hidden
            self.cells.append(DCGRUCell(in_dim, hidden, K=K))

        self.proj = nn.Linear(hidden, out_len)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B,T,N,D)
        B, T, N, D = h.shape
        A = self.A.to(h.device)
        A_fwd = rw_normalize(A)
        A_bwd = rw_normalize(A.t())

        hs = [torch.zeros(B, N, self.hidden, device=h.device) for _ in range(self.num_layers)]

        for t in range(T):
            x_t = h[:, t]  # (B,N,D)
            for l, cell in enumerate(self.cells):
                hs[l] = cell(x_t, hs[l], A_fwd, A_bwd)
                if self.dropout > 0 and self.training:
                    hs[l] = F.dropout(hs[l], p=self.dropout, training=True)
                x_t = hs[l]

        # multi-horizon projection from last layer hidden
        y = self.proj(hs[-1])  # (B,N,out_len)
        return y.permute(0, 2, 1).unsqueeze(-1)  # (B,out_len,N,1)

