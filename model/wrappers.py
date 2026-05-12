import torch
import torch.nn as nn

from covariate_encoder import CovariateEncoder

class ModelWithEncoder(nn.Module):
    """Wrap a backbone (H->Y) so it can accept raw 6-channel input (x6)."""

    def __init__(self, backbone: nn.Module, d_model: int = 64, day_type_size: int = 4):
        super().__init__()
        self.encoder = CovariateEncoder(d_model=d_model, day_type_size=day_type_size)
        self.backbone = backbone

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x6)
        return self.backbone(h)

class NodeFlattenWrapper(nn.Module):
    """Share parameters across nodes by flattening N into the batch (B*N)."""

    def __init__(self, seq_backbone: nn.Module):
        super().__init__()
        self.seq_backbone = seq_backbone

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B,T,N,D)
        B, T, N, D = h.shape
        x = h.permute(0, 2, 1, 3).reshape(B * N, T, D)   # (B*N,T,D)
        y = self.seq_backbone(x)                         # (B*N,To,1)
        To = y.shape[1]
        y = y.reshape(B, N, To, 1).permute(0, 2, 1, 3)   # (B,To,N,1)
        return y

