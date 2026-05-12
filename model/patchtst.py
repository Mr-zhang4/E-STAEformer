import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchTSTSeq(nn.Module):
    # PatchTST-style sequence Transformer. Use with NodeFlattenWrapper.
    def __init__(self, d_model: int = 64, out_len: int = 12, patch_len: int = 3, stride: int = 1,
                 n_heads: int = 4, n_layers: int = 3, ff_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.out_len = out_len
        self.patch_len = patch_len
        self.stride = stride

        self.patch_proj = nn.Linear(patch_len * d_model, d_model)
        self.pos_emb = None

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_len))

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if T < self.patch_len:
            x = F.pad(x, (0, 0, self.patch_len - T, 0))
        patches = x.unfold(1, self.patch_len, self.stride)            # (B,P,patch_len,D)
        return patches.contiguous().view(B, patches.size(1), self.patch_len * D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self._patchify(x)
        z = self.patch_proj(p)                                        # (B,P,D)
        P = z.size(1)
        if (self.pos_emb is None) or (self.pos_emb.size(1) != P):
            self.pos_emb = nn.Parameter(torch.zeros(1, P, self.d_model, device=z.device))
        z = self.encoder(z + self.pos_emb)
        return self.head(z[:, -1]).unsqueeze(-1)

