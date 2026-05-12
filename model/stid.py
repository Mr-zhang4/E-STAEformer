import torch
import torch.nn as nn
import torch.nn.functional as F


class STID(nn.Module):
    """STID-style strong simple baseline.

    This is a *simple but competitive* baseline often used as a sanity/strong baseline:
    - Add a learnable node embedding (identity)
    - Flatten time dimension and use an MLP head

    Plug-in interface:
      input h: (B,T,N,d_model)
      output y: (B,out_len,N,1)

    Notes:
      - Works well when combined with your unified 6-channel CovariateEncoder.
    """

    def __init__(
        self,
        num_nodes: int,
        d_model: int = 64,
        in_len: int = 12,
        out_len: int = 12,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_len = in_len
        self.out_len = out_len
        self.d_model = d_model

        self.node_emb = nn.Embedding(num_nodes, d_model)

        self.mlp = nn.Sequential(
            nn.Linear(in_len * d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_len),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B,T,N,D)
        B, T, N, D = h.shape
        assert T == self.in_len, f"STID expects in_len={self.in_len}, got T={T}"
        node_id = torch.arange(N, device=h.device)
        ne = self.node_emb(node_id)[None, None, :, :]  # (1,1,N,D)
        h = h + ne

        x = h.permute(0, 2, 1, 3).reshape(B * N, T * D)
        y = self.mlp(x)  # (B*N,out_len)
        return y.view(B, N, self.out_len, 1).permute(0, 2, 1, 3)

