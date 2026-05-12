import math
from typing import Optional

import torch
import torch.nn as nn


# =========================================================
# Attention layers
# =========================================================
class AttentionLayer(nn.Module):
    """Standard multi-head attention over the -2 dimension (sequence length)."""

    def __init__(self, model_dim: int, num_heads: int = 8, mask: bool = False):
        super().__init__()
        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.head_dim = model_dim // num_heads

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        query/key/value: (..., L, D)
        attention is performed over L
        """
        batch_size = query.shape[0]
        tgt_len = query.shape[-2]
        src_len = key.shape[-2]

        q = self.FC_Q(query)
        k = self.FC_K(key)
        v = self.FC_V(value)

        # split heads by chunking last dim and concatenating on batch dim
        q = torch.cat(torch.split(q, self.head_dim, dim=-1), dim=0)  # (B*H, ..., L, d)
        k = torch.cat(torch.split(k, self.head_dim, dim=-1), dim=0)
        v = torch.cat(torch.split(v, self.head_dim, dim=-1), dim=0)

        k_t = k.transpose(-1, -2)  # (B*H, ..., d, L)
        attn_score = (q @ k_t) / math.sqrt(self.head_dim)  # (B*H, ..., L, L)

        if self.mask:
            mask = torch.ones(tgt_len, src_len, dtype=torch.bool, device=query.device).tril()
            attn_score = attn_score.masked_fill(~mask, -torch.inf)

        attn = torch.softmax(attn_score, dim=-1)
        out = attn @ v  # (B*H, ..., L, d)

        # merge heads
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)  # (B, ..., L, D)
        out = self.out_proj(out)
        return out, attn


class LowRankBiasAttentionLayer(nn.Module):
    """
    Multi-head attention with a LOW-RANK additive term in logits:
        logits_ij = (Q_i K_j^T)/sqrt(d) + u_i v_j

    Efficient implementation: append scalar to q/k
        [Q_i, u_i] · [K_j, v_j]  ==  Q_i K_j^T + u_i v_j
    """

    def __init__(self, model_dim: int, num_heads: int = 8, mask: bool = False):
        super().__init__()
        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.head_dim = model_dim // num_heads

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias_u: Optional[torch.Tensor] = None,
        bias_v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        query/key/value: (B, ..., L, D)
        bias_u, bias_v: (B, ..., L)  (same leading dims as query except last dim D)
        """
        batch_size = query.shape[0]
        tgt_len = query.shape[-2]
        src_len = key.shape[-2]

        q = self.FC_Q(query)
        k = self.FC_K(key)
        v = self.FC_V(value)

        # split heads
        q = torch.cat(torch.split(q, self.head_dim, dim=-1), dim=0)  # (B*H, ..., L, d)
        k = torch.cat(torch.split(k, self.head_dim, dim=-1), dim=0)
        v = torch.cat(torch.split(v, self.head_dim, dim=-1), dim=0)

        # append scalar dim for low-rank bias
        if bias_u is not None and bias_v is not None:
            bu = bias_u.repeat(self.num_heads, *([1] * (bias_u.dim() - 1)))  # (B*H, ..., L)
            bv = bias_v.repeat(self.num_heads, *([1] * (bias_v.dim() - 1)))

            bu = bu.unsqueeze(-1)  # (B*H, ..., L, 1)
            bv = bv.unsqueeze(-1)

            q = torch.cat([q, bu], dim=-1)  # (B*H, ..., L, d+1)
            k = torch.cat([k, bv], dim=-1)  # (B*H, ..., L, d+1)

            scale = math.sqrt(self.head_dim + 1.0)
        else:
            scale = math.sqrt(self.head_dim)

        k_t = k.transpose(-1, -2)
        attn_score = (q @ k_t) / scale  # (B*H, ..., L, L)

        if self.mask:
            mask = torch.ones(tgt_len, src_len, dtype=torch.bool, device=query.device).tril()
            attn_score = attn_score.masked_fill(~mask, -torch.inf)

        attn = torch.softmax(attn_score, dim=-1)
        out = attn @ v

        # merge heads
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)
        out = self.out_proj(out)
        return out, attn


class SelfAttentionLayer(nn.Module):
    """
    attention + FFN + residual + LN

    dim selects which axis to attend over:
      dim=1 -> temporal attention over T
      dim=2 -> spatial attention over N

    x always comes in as (B, T, N, D).
    Internally we transpose dim <-> -2 so that attention length becomes -2.
    """

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        mask: bool = False,
        use_lowrank_bias: bool = False,
    ):
        super().__init__()
        self.use_lowrank_bias = use_lowrank_bias
        self.attn = LowRankBiasAttentionLayer(model_dim, num_heads, mask) if use_lowrank_bias else AttentionLayer(model_dim, num_heads, mask)

        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        dim: int,
        bias_u: Optional[torch.Tensor] = None,
        bias_v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, T, N, D)

        After transpose:
          - dim=2 (spatial): x -> (B, T, N, D)  (length=N)
                bias_u/bias_v should be (B, T, N)
          - dim=1 (temporal): x -> (B, N, T, D) (length=T)
                bias_u/bias_v should be (B, N, T)
        """
        x = x.transpose(dim, -2)  # move target length to -2

        residual = x
        if self.use_lowrank_bias:
            out, attn = self.attn(x, x, x, bias_u=bias_u, bias_v=bias_v)
        else:
            out, attn = self.attn(x, x, x)

        out = self.drop1(out)
        out = self.ln1(residual + out)

        residual = out
        out = self.feed_forward(out)
        out = self.drop2(out)
        out = self.ln2(residual + out)

        out = out.transpose(dim, -2)
        return out, attn


# =========================================================
# Gated Fusion (Weather -> Traffic)
# =========================================================
class GatedFusion(nn.Module):
    """
    Residual-style gated injection:
      z = sigmoid(MLP([h_tr, h_env]))
      h_fused = h_tr + z * proj_env(h_env)

    Benefits:
      - keeps traffic dominant
      - lets weather matter when needed (e.g., heavy rain)
    """

    def __init__(self, traffic_dim: int, env_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(traffic_dim + env_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.env_proj = nn.Sequential(
            nn.Linear(env_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, traffic_dim),
        )

    def forward(self, h_traffic: torch.Tensor, h_env: torch.Tensor) -> torch.Tensor:
        # h_traffic: (B,T,N,D)
        # h_env:     (B,T,N,E)
        z = torch.sigmoid(self.gate(torch.cat([h_traffic, h_env], dim=-1)))  # (B,T,N,1)
        inj = self.env_proj(h_env)  # (B,T,N,D)
        return h_traffic + z * inj


# =========================================================
# STAEformer (Dual-Stream Dynamic Adjustment + Gated Fusion)
# =========================================================
class STAEformer(nn.Module):
    """
    Madrid / MTD enriched 6-channel:
      0: traffic
      1: tod (0~1 float; index = tod*steps_per_day)
      2: dow (0~6 int)
      3: day_type (0~3 int)
      4: temperature (continuous)
      5: precipitation (continuous)

    Innovation re-organized:
      1) Dual-Stream Dynamic Adjustment
         - Spatial Low-Rank Bias: env -> bias on spatial attention logits
         - Temporal Low-Rank Bias: env -> bias on temporal attention logits (captures rain-induced longer lag)
      2) Gated Modality Fusion
         - weather injected into traffic embedding via gated residual (no naive concat)

    Stability:
      - gate bias init negative => starts near baseline, learns to use env when helpful
      - temporal bias uses low-rank (rank-1), broadcast over nodes (stable & cheap)
    """

    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        steps_per_day: int = 96,
        input_dim: int = 6,
        output_dim: int = 1,
        input_embedding_dim: int = 24,
        tod_embedding_dim: int = 24,
        dow_embedding_dim: int = 24,
        spatial_embedding_dim: int = 0,
        adaptive_embedding_dim: int = 80,
        feed_forward_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_mixed_proj: bool = True,

        # keep compatibility with your YAML key spelling
        data_type_embedding_idm: int = 24,

        # Env-conditioned dynamic settings
        use_env_dyn_bias: bool = True,          # enables spatial dynamic bias
        use_env_temporal_bias: bool = True,     # enables temporal dynamic bias
        use_gated_fusion: bool = True,          # enables gated weather injection

        cond_dim: int = 64,
        weather_emb_dim: int = 24,              # time-only weather embedding dim
        gate_hidden_dim: int = 64,
        gate_init_bias: float = -3.0,

        # node-wise weather embedding dim for gated fusion
        weather_node_emb_dim: int = 16,
        fusion_hidden_dim: int = 64,

        # optional: include day_type embedding as node feature (usually not needed)
        include_day_type_feature: bool = False,

        **kwargs,  # swallow extra YAML keys safely
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_mixed_proj = use_mixed_proj

        self.use_env_dyn_bias = bool(use_env_dyn_bias)
        self.use_env_temporal_bias = bool(use_env_temporal_bias) and self.use_env_dyn_bias
        self.use_gated_fusion = bool(use_gated_fusion)

        # ===== Traffic backbone =====
        self.traffic_proj = nn.Linear(1, input_embedding_dim)

        # ===== Node-wise weather embedding for fusion =====
        self.weather_node_proj = nn.Sequential(
            nn.Linear(2, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_dim, weather_node_emb_dim),
        )
        self.gated_fusion = GatedFusion(
            traffic_dim=input_embedding_dim,
            env_dim=weather_node_emb_dim,
            hidden_dim=fusion_hidden_dim,
        )

        # ===== Time embeddings (node-wise) =====
        self.tod_embedding = nn.Embedding(self.steps_per_day, tod_embedding_dim) if tod_embedding_dim > 0 else None
        self.dow_embedding = nn.Embedding(7, dow_embedding_dim) if dow_embedding_dim > 0 else None

        # ===== Day type embedding (categorical) =====
        self.day_type_vocab_size = 4
        self.day_type_embedding_dim = int(data_type_embedding_idm) if int(data_type_embedding_idm) > 0 else 0
        self.day_type_embedding = nn.Embedding(self.day_type_vocab_size, self.day_type_embedding_dim) if self.day_type_embedding_dim > 0 else None
        self.include_day_type_feature = bool(include_day_type_feature)

        # ===== Optional node & adaptive embeddings (as in STAEformer) =====
        self.spatial_embedding_dim = spatial_embedding_dim
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(torch.empty(num_nodes, spatial_embedding_dim))
            nn.init.xavier_uniform_(self.node_emb)
        else:
            self.node_emb = None

        self.adaptive_embedding_dim = adaptive_embedding_dim
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            nn.init.xavier_uniform_(self.adaptive_embedding)
        else:
            self.adaptive_embedding = None

        # ===== Model dim (features fed into Transformer) =====
        self.model_dim = (
            input_embedding_dim
            + (tod_embedding_dim if self.tod_embedding is not None else 0)
            + (dow_embedding_dim if self.dow_embedding is not None else 0)
            + (self.day_type_embedding_dim if (self.include_day_type_feature and self.day_type_embedding is not None) else 0)
            + (spatial_embedding_dim if spatial_embedding_dim > 0 else 0)
            + (adaptive_embedding_dim if adaptive_embedding_dim > 0 else 0)
        )

        # ===== Condition Generator (time-only) =====
        # Z_cond(t) = MLP( concat( Emb(tod,dow,day_type), WeatherMLP(temp,precip) ) )
        if self.use_env_dyn_bias:
            # time-only weather embedding
            self.weather_proj = nn.Sequential(
                nn.Linear(2, gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim, weather_emb_dim),
            )

            time_cond_dim = 0
            if self.tod_embedding is not None:
                time_cond_dim += tod_embedding_dim
            if self.dow_embedding is not None:
                time_cond_dim += dow_embedding_dim
            if self.day_type_embedding is not None:
                time_cond_dim += self.day_type_embedding_dim

            cond_in_dim = time_cond_dim + weather_emb_dim
            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_in_dim, gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim, cond_dim),
            )

            # gate g(t): (0,1) controls strength of dynamic terms
            self.gate_mlp = nn.Sequential(
                nn.Linear(cond_dim, gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim, 1),
            )
            nn.init.constant_(self.gate_mlp[-1].bias, gate_init_bias)

            # Spatial low-rank u/v via node sensitivities
            self.node_sens_u = nn.Parameter(torch.empty(num_nodes, cond_dim))
            self.node_sens_v = nn.Parameter(torch.empty(num_nodes, cond_dim))
            nn.init.xavier_uniform_(self.node_sens_u)
            nn.init.xavier_uniform_(self.node_sens_v)

            # Temporal low-rank u/v (global, then broadcast to nodes)
            if self.use_env_temporal_bias:
                self.t_u_proj = nn.Sequential(
                    nn.Linear(cond_dim, gate_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(gate_hidden_dim, 1),
                )
                self.t_v_proj = nn.Sequential(
                    nn.Linear(cond_dim, gate_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(gate_hidden_dim, 1),
                )

        # ===== Transformer layers =====
        # Temporal layers: enable low-rank bias only if temporal bias is enabled
        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.model_dim,
                    feed_forward_dim,
                    num_heads,
                    dropout,
                    mask=False,
                    use_lowrank_bias=self.use_env_temporal_bias,
                )
                for _ in range(num_layers)
            ]
        )
        # Spatial layers: enable low-rank bias if spatial bias enabled
        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.model_dim,
                    feed_forward_dim,
                    num_heads,
                    dropout,
                    mask=False,
                    use_lowrank_bias=self.use_env_dyn_bias,
                )
                for _ in range(num_layers)
            ]
        )

        # ===== Output head =====
        if self.use_mixed_proj:
            self.output_proj = nn.Linear(in_steps * self.model_dim, out_steps * output_dim)
        else:
            self.temporal_proj = nn.Linear(in_steps, out_steps)
            self.out_linear = nn.Linear(self.model_dim, output_dim)

    # -------------------------
    # Condition generator (time-only)
    # -------------------------
    def _extract_time_only_context(self, x_raw: torch.Tensor):
        """
        x_raw: (B,T,N,6)
        Return:
          tod_t: (B,T) float in [0,1]
          dow_t: (B,T) int
          day_t: (B,T) int
          weather_t: (B,T,2) float (temp,precip)
        """
        # Use node 0 for discrete calendar signals (avoid mean->fraction issues)
        tod_t = x_raw[:, :, 0, 1]
        dow_t = x_raw[:, :, 0, 2]
        day_t = x_raw[:, :, 0, 3]

        # Weather is usually broadcast; mean over nodes is safe
        weather_t = x_raw[:, :, :, 4:6].mean(dim=2)  # (B,T,2)
        return tod_t, dow_t, day_t, weather_t

    def _make_cond(self, x_raw: torch.Tensor):
        """
        Build:
          z: (B,T,cond_dim)
          g: (B,T,1)
          spatial u/v: (B,T,N)
        """
        tod_t, dow_t, day_t, weather_t = self._extract_time_only_context(x_raw)

        parts = []

        if self.tod_embedding is not None:
            tod_idx = (tod_t * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            parts.append(self.tod_embedding(tod_idx))  # (B,T,d_tod)

        if self.dow_embedding is not None:
            dow_idx = dow_t.long().clamp(0, 6)
            parts.append(self.dow_embedding(dow_idx))  # (B,T,d_dow)

        if self.day_type_embedding is not None:
            day_idx = day_t.long().clamp(0, self.day_type_vocab_size - 1)
            parts.append(self.day_type_embedding(day_idx))  # (B,T,d_day)

        w_emb = self.weather_proj(weather_t)  # (B,T,weather_emb_dim)
        parts.append(w_emb)

        cond_in = torch.cat(parts, dim=-1)
        z = self.cond_mlp(cond_in)  # (B,T,cond_dim)

        g = torch.sigmoid(self.gate_mlp(z))  # (B,T,1)
        g_sqrt = torch.sqrt(g.clamp(min=1e-6))

        # Spatial low-rank u/v: (B,T,cond) @ (cond,N) -> (B,T,N)
        u = torch.matmul(z, self.node_sens_u.t())
        v = torch.matmul(z, self.node_sens_v.t())
        u = torch.tanh(u) * g_sqrt
        v = torch.tanh(v) * g_sqrt

        return z, g, u, v

    def _make_temporal_bias(self, z: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Temporal low-rank bias for temporal attention:
          After transpose inside temporal attention, sequence length is T and tensor is (B,N,T,D).
          So bias_u/bias_v should be (B,N,T).

        We generate global u_t/v_t (B,T), then broadcast to all nodes.
        """
        # z: (B,T,cond_dim), g: (B,T,1)
        u_t = self.t_u_proj(z).squeeze(-1)  # (B,T)
        v_t = self.t_v_proj(z).squeeze(-1)  # (B,T)

        u_t = torch.tanh(u_t)
        v_t = torch.tanh(v_t)

        g_sqrt = torch.sqrt(g.clamp(min=1e-6)).squeeze(-1)  # (B,T)
        u_t = u_t * g_sqrt
        v_t = v_t * g_sqrt

        # broadcast to nodes: (B,1,T) -> (B,N,T)
        bu = u_t.unsqueeze(1).expand(-1, self.num_nodes, -1).contiguous()
        bv = v_t.unsqueeze(1).expand(-1, self.num_nodes, -1).contiguous()
        return bu, bv

    # -------------------------
    # Main forward
    # -------------------------
    def forward(self, x_raw: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        """
        x_raw: (B, in_steps, N, 6)
        return: (B, out_steps, N, 1)
        """
        B = x_raw.shape[0]

        # Build env-conditioned biases once (cheap) so both temporal & spatial can use them
        if self.use_env_dyn_bias:
            z, g, bias_u_s, bias_v_s = self._make_cond(x_raw)  # spatial u/v: (B,T,N)
            if self.use_env_temporal_bias:
                bias_u_t, bias_v_t = self._make_temporal_bias(z, g)  # (B,N,T)
            else:
                bias_u_t, bias_v_t = None, None
        else:
            bias_u_s = bias_v_s = None
            bias_u_t = bias_v_t = None

        # ----- build node-wise features -----
        feats = []

        # traffic embedding
        traffic = x_raw[..., :1]  # (B,T,N,1)
        h_tr = self.traffic_proj(traffic)  # (B,T,N,D_tr)

        # gated weather injection (node-wise)
        if self.use_gated_fusion:
            weather_node = x_raw[..., 4:6]  # (B,T,N,2)
            h_env = self.weather_node_proj(weather_node)  # (B,T,N,E)
            h_tr = self.gated_fusion(h_tr, h_env)

        feats.append(h_tr)

        # tod embedding (node-wise)
        if self.tod_embedding is not None:
            tod = x_raw[..., 1]
            tod_idx = (tod * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            feats.append(self.tod_embedding(tod_idx))

        # dow embedding (node-wise)
        if self.dow_embedding is not None:
            dow = x_raw[..., 2].long().clamp(0, 6)
            feats.append(self.dow_embedding(dow))

        # optionally include day_type as node feature
        if self.include_day_type_feature and self.day_type_embedding is not None:
            day = x_raw[..., 3].long().clamp(0, self.day_type_vocab_size - 1)
            feats.append(self.day_type_embedding(day))

        # spatial embedding
        if self.node_emb is not None:
            spatial = self.node_emb.unsqueeze(0).unsqueeze(0).expand(B, self.in_steps, -1, -1)
            feats.append(spatial)

        # adaptive embedding
        if self.adaptive_embedding is not None:
            adp = self.adaptive_embedding.unsqueeze(0).expand(B, -1, -1, -1)
            feats.append(adp)

        x = torch.cat(feats, dim=-1)  # (B,T,N,model_dim)
        attns_t = []
        attns_s = []
        # ----- temporal attention (with optional temporal bias) -----
        for layer in self.attn_layers_t:
            x, attn = layer(x, dim=1, bias_u=bias_u_t, bias_v=bias_v_t)
            if return_attn:
                attns_t.append(attn)
        # ----- spatial attention (with optional spatial bias) -----
        for layer in self.attn_layers_s:
            x, attn = layer(x, dim=2, bias_u=bias_u_s, bias_v=bias_v_s)
            if return_attn:
                attns_s.append(attn)  
        # ----- output -----
        if self.use_mixed_proj:
            out = x.transpose(1, 2)  # (B,N,T,D)
            out = out.reshape(B, self.num_nodes, self.in_steps * self.model_dim)
            out = self.output_proj(out).view(B, self.num_nodes, self.out_steps, self.output_dim)
            out = out.transpose(1, 2)  # (B,out_steps,N,1)
            if return_attn:
                return out, (attns_t, attns_s)
            return out

        out = x.transpose(1, 3)          # (B,D,N,T)
        out = self.temporal_proj(out)    # (B,D,N,out_steps)
        out = out.transpose(1, 3)        # (B,out_steps,N,D)
        out = self.out_linear(out)       # (B,out_steps,N,1)
        if return_attn:
            return out, (attns_t, attns_s)

        return out


if __name__ == "__main__":
    # quick sanity check
    model = STAEformer(
        num_nodes=553,
        in_steps=12,
        out_steps=12,
        steps_per_day=96,
        input_dim=6,
        output_dim=1,
        input_embedding_dim=24,
        tod_embedding_dim=24,
        dow_embedding_dim=24,
        adaptive_embedding_dim=80,
        feed_forward_dim=256,
        num_heads=4,
        num_layers=3,
        dropout=0.1,
        use_mixed_proj=True,
        data_type_embedding_idm=24,
        use_env_dyn_bias=True,
        use_env_temporal_bias=True,
        use_gated_fusion=True,
        cond_dim=64,
        weather_emb_dim=24,
        gate_hidden_dim=64,
        gate_init_bias=-3.0,
        weather_node_emb_dim=16,
        fusion_hidden_dim=64,
        include_day_type_feature=False,
    )

    x = torch.randn(2, 12, 553, 6)
    y = model(x)
    print("output:", y.shape)  # (2, 12, 553, 1)

