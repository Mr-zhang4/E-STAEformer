import torch
import torch.nn as nn

class CovariateEncoder(nn.Module):
    """Standard covariate encoder for 6-channel enriched traffic input.

    Input:
        x: (B, T, N, 6) where channels = [traffic, tod, dow, day_type, temperature, precipitation]
            - traffic/temperature/precipitation: continuous (assumed already standardized)
            - tod/dow/day_type: discrete integers
              * tod for 15-min sampling: 0..95 (96 bins)
              * dow: 0..6
              * day_type: 0..(day_type_size-1)

    Output:
        h: (B, T, N, d_model)
    """

    def __init__(self, d_model: int = 64, day_type_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.day_type_size = day_type_size

        # Continuous parts
        self.traffic_fc = nn.Linear(1, d_model)
        self.weather_mlp = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Discrete parts
        self.tod_emb = nn.Embedding(96, d_model)
        self.dow_emb = nn.Embedding(7, d_model)
        self.day_emb = nn.Embedding(day_type_size, d_model)

        # Fuse (concat -> project)
        self.fuse = nn.Linear(d_model * 5, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        traffic = x[..., 0:1]
        tod = x[..., 1].long().clamp_(0, 95)
        dow = x[..., 2].long().clamp_(0, 6)
        day = x[..., 3].long().clamp_(0, self.day_type_size - 1)
        weather = x[..., 4:6]

        h = torch.cat(
            [
                self.traffic_fc(traffic),
                self.tod_emb(tod),
                self.dow_emb(dow),
                self.day_emb(day),
                self.weather_mlp(weather),
            ],
            dim=-1,
        )

        return self.fuse(h)

