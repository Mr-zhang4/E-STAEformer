# model/pdformer.py
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_attn_mask_from_adj(A: torch.Tensor) -> torch.Tensor:
    """
    A: (N,N) adjacency-like matrix. Non-zero means connected/allowed.
    return attn_mask: (N,N) bool mask where True means "blocked" in PyTorch MHA.
    PyTorch MultiheadAttention uses attn_mask with True/-inf meaning not allowed.
    """
    # allow self-loop
    A = A.clone()
    A.fill_diagonal_(1.0)
    # blocked where A == 0
    blocked = (A == 0)
    return blocked  # bool


class SpatialMHA(nn.Module):
    """Spatial self-attention over node dimension N for each time step."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B,T,N,D)
        attn_mask: (N,N) bool mask (True means blocked), shared across batch & time
        return: (B,T,N,D)
        """
        B, T, N, D = x.shape
        # treat each (B,T) slice as a "batch item" with length=N
        z = x.reshape(B * T, N, D)  # (B*T,N,D)
        out, _ = self.mha(z, z, z, attn_mask=attn_mask, need_weights=False)
        out = self.dropout(out)
        out = out.reshape(B, T, N, D)
        return out


class TemporalMHA(nn.Module):
    """Temporal self-attention over time dimension T for each node."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,T,N,D)
        return: (B,T,N,D)
        """
        B, T, N, D = x.shape
        z = x.permute(0, 2, 1, 3).contiguous().reshape(B * N, T, D)  # (B*N,T,D)
        out, _ = self.mha(z, z, z, need_weights=False)
        out = self.dropout(out)
        out = out.reshape(B, N, T, D).permute(0, 2, 1, 3).contiguous()  # (B,T,N,D)
        return out


class PDFormerBlock(nn.Module):
    """
    A practical PDFormer-like block for your baseline pipeline:
      1) Spatial attention over N (optional, can be adjacency-masked)
      2) Temporal attention over T
      3) FFN
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        use_spatial: bool = True,
    ):
        super().__init__()
        self.use_spatial = bool(use_spatial)

        if self.use_spatial:
            self.s_attn = SpatialMHA(d_model, n_heads, dropout)

        self.t_attn = TemporalMHA(d_model, n_heads, dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

        self.norm_s = nn.LayerNorm(d_model)
        self.norm_t = nn.LayerNorm(d_model)
        self.norm_f = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, spatial_attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B,T,N,D)
        if self.use_spatial:
            xs = self.norm_s(x)
            x = x + self.s_attn(xs, attn_mask=spatial_attn_mask)

        xt = self.norm_t(x)
        x = x + self.t_attn(xt)

        xf = self.norm_f(x)
        x = x + self.ffn(xf)
        return x


class PDFormer(nn.Module):
    """
    Backbone-style PDFormer for your current training pipeline.

    Input : h (B, in_steps, N, d_model)   -- comes from CovariateEncoder
    Output: y (B, out_steps, N, 1)

    Notes:
      - This is a *baseline-friendly* PDFormer variant that supports:
          * spatial attention across nodes (optionally masked by adjacency)
          * temporal attention across time
      - If you provide A (adjacency), it will mask spatial attention (short-range bias).
        If you don't provide A, it becomes global spatial attention (still valid baseline).
    """
    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        use_spatial: bool = True,
        A: Optional[torch.Tensor] = None,   # (N,N) float/bool adjacency
        output_dim: int = 1,
        use_pos_emb: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.in_steps = int(in_steps)
        self.out_steps = int(out_steps)
        self.d_model = int(d_model)
        self.output_dim = int(output_dim)
        self.use_pos_emb = bool(use_pos_emb)

        # Optional positional embedding over time
        if self.use_pos_emb:
            self.pos_emb = nn.Parameter(torch.zeros(1, self.in_steps, 1, self.d_model))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
        else:
            self.pos_emb = None

        # Spatial attention mask from adjacency (if provided)
        self.spatial_attn_mask = None
        if A is not None:
            if not isinstance(A, torch.Tensor):
                A = torch.tensor(A, dtype=torch.float32)
            # register buffer so it moves with .to(device)
            mask = _build_attn_mask_from_adj(A.float())
            self.register_buffer("_spatial_attn_mask", mask)
            self.spatial_attn_mask = self._spatial_attn_mask

        self.blocks = nn.ModuleList(
            [
                PDFormerBlock(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    ff_dim=ff_dim,
                    dropout=dropout,
                    use_spatial=use_spatial,
                )
                for _ in range(n_layers)
            ]
        )

        # Prediction head: use last time token per node -> multi-horizon
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.out_steps * self.output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (B,T,N,D)
        """
        if h.dim() != 4:
            raise ValueError(f"Expected h (B,T,N,D), got {tuple(h.shape)}")
        B, T, N, D = h.shape
        if N != self.num_nodes:
            raise ValueError(f"num_nodes mismatch: got N={N}, expected {self.num_nodes}")
        if T != self.in_steps:
            raise ValueError(f"in_steps mismatch: got T={T}, expected {self.in_steps}")
        if D != self.d_model:
            raise ValueError(f"d_model mismatch: got D={D}, expected {self.d_model}")

        x = h
        if self.pos_emb is not None:
            x = x + self.pos_emb  # (1,T,1,D) broadcast

        for blk in self.blocks:
            x = blk(x, spatial_attn_mask=self.spatial_attn_mask)

        # last step per node
        last = x[:, -1, :, :]  # (B,N,D)
        y = self.head(last)    # (B,N,out*1)
        y = y.view(B, N, self.out_steps, self.output_dim).permute(0, 2, 1, 3).contiguous()
        return y
