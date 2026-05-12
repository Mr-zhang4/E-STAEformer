import torch
import torch.nn as nn
import torch.nn.functional as F

def nconv(x, A):
    # x: (B, C, N, T), A: (N, N)
    return torch.einsum('bcnt,nm->bcmt', (x, A))

class DiffusionConv(nn.Module):
    """Diffusion convolution (Graph WaveNet)."""

    def __init__(self, c_in, c_out, K):
        super().__init__()
        self.K = K
        self.mlp = nn.Conv2d((2 * K + 1) * c_in, c_out, kernel_size=(1, 1))

    def forward(self, x, A_fwd, A_bwd):
        out = [x]
        x1 = x
        for _ in range(self.K):
            x1 = nconv(x1, A_fwd)
            out.append(x1)
        x2 = x
        for _ in range(self.K):
            x2 = nconv(x2, A_bwd)
            out.append(x2)
        h = torch.cat(out, dim=1)
        return self.mlp(h)

class GraphWaveNet(nn.Module):
    """Standard Graph WaveNet core (WaveNet + diffusion GCN + adaptive adjacency)."""

    def __init__(
        self,
        num_nodes: int,
        d_model: int = 64,
        out_len: int = 12,
        blocks: int = 2,
        layers_per_block: int = 2,
        kernel_size: int = 2,
        K: int = 2,
        dropout: float = 0.3,
        adaptive_adj: bool = True,
        embed_dim: int = 10,
        supports=None,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_len = out_len
        self.dropout = dropout
        self.K = K
        self.supports = supports or []
        self.adaptive_adj = adaptive_adj

        self.start_conv = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))

        if adaptive_adj:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim), requires_grad=True)
            self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes), requires_grad=True)

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.graph_convs = nn.ModuleList()

        receptive_field = 1
        for _ in range(blocks):
            dilation = 1
            for _ in range(layers_per_block):
                pad = (kernel_size - 1) * dilation
                self.filter_convs.append(nn.Conv2d(d_model, d_model, (1, kernel_size), dilation=(1, dilation), padding=(0, pad)))
                self.gate_convs.append(nn.Conv2d(d_model, d_model, (1, kernel_size), dilation=(1, dilation), padding=(0, pad)))
                self.residual_convs.append(nn.Conv2d(d_model, d_model, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(d_model, d_model, kernel_size=(1, 1)))
                self.graph_convs.append(DiffusionConv(d_model, d_model, K=K))

                receptive_field += (kernel_size - 1) * dilation
                dilation *= 2

        self.receptive_field = receptive_field
        self.end_conv_1 = nn.Conv2d(d_model, d_model, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(d_model, out_len, kernel_size=(1, 1))

    def _calc_adaptive_adj(self):
        return F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)

    @staticmethod
    def _rw_normalize(adj: torch.Tensor):
        d = adj.sum(1)
        d_inv = torch.pow(d, -1)
        d_inv[torch.isinf(d_inv)] = 0.0
        return torch.diag(d_inv) @ adj

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B,T,N,D) -> (B,D,N,T)
        B, T, N, D = h.shape
        x = h.permute(0, 3, 2, 1)

        # left-pad time to receptive field
        if T < self.receptive_field:
            x = F.pad(x, (self.receptive_field - T, 0, 0, 0))

        x = self.start_conv(x)
        skip = None

        if self.adaptive_adj:
            A = self._calc_adaptive_adj()
        elif len(self.supports) > 0:
            A = self.supports[0].to(x.device)
        else:
            A = torch.eye(N, device=x.device)

        A_fwd = self._rw_normalize(A)
        A_bwd = self._rw_normalize(A.t())

        for i in range(len(self.filter_convs)):
            residual = x

            f = torch.tanh(self.filter_convs[i](x))
            g = torch.sigmoid(self.gate_convs[i](x))
            
            x = f * g
            x = x[..., -residual.size(3):]
            x = F.dropout(x, self.dropout, training=self.training)
            x = x + self.residual_convs[i](residual)

            s = self.skip_convs[i](x)
            skip = s if skip is None else (skip + s)

            x = self.graph_convs[i](x, A_fwd, A_bwd)
            x = x + self.residual_convs[i](residual)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)                # (B,out_len,N,T')
        return x[:, :, :, -1].unsqueeze(-1)   # (B,out_len,N,1)

