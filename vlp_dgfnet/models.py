"""Dual-channel ranging and confidence-guided graph positioning models."""

import torch
from torch import nn


class DepthwiseSeparableConv(nn.Module):
    """Depthwise spatial filtering followed by channel mixing."""
    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SqueezeExcitation(nn.Module):
    """Reweight fused feature channels using global context."""
    def __init__(self, channels: int = 256, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False), nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x).flatten(1))[:, :, None, None]


class RangingNet(nn.Module):
    """Predict per-anchor distance and log-variance from two CWT channels."""
    def __init__(self, num_anchors: int = 8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            DepthwiseSeparableConv(64, 128, (2, 2)),
            DepthwiseSeparableConv(128, 256, (2, 5)),
            SqueezeExcitation(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.shared = nn.Sequential(
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(256, 128), nn.GELU(),
        )
        self.distance_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, num_anchors))
        self.logvar_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, num_anchors))
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.uniform_(self.logvar_head[-1].weight, -0.001, 0.001)
        nn.init.zeros_(self.logvar_head[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            if torch.rand((), device=x.device) < 0.5:
                x = x + 0.02 * torch.randn_like(x)
            if torch.rand((), device=x.device) < 0.5:
                x = x * (1 + 0.2 * (torch.rand((), device=x.device) - 0.5))
        h = self.shared(self.features(x))
        return self.distance_head(h), self.logvar_head(h)


class DynamicGraphNet(nn.Module):
    """Select confident anchors and regress a horizontal receiver position."""
    def __init__(self, led_coords_m: list[list[float]], hidden_dim: int = 128, top_k: int = 5):
        super().__init__()
        coords = torch.tensor(led_coords_m, dtype=torch.float32)
        if coords.shape != (8, 3) or not 1 <= top_k <= 8:
            raise ValueError("Expected eight 3D LED coordinates and top_k between 1 and 8")
        self.top_k = top_k
        self.register_buffer("led_coords", coords)
        self.adjacency = nn.Parameter(torch.exp(-torch.cdist(coords, coords)))
        self.node_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.scorer = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 1))
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2)
        )

    def forward(self, distances_m: torch.Tensor, sigma_m: torch.Tensor) -> torch.Tensor:
        batch_size = distances_m.shape[0]
        coords = self.led_coords.unsqueeze(0).expand(batch_size, -1, -1)
        features = torch.cat((coords, distances_m.unsqueeze(-1), sigma_m.unsqueeze(-1)), dim=-1)
        h = self.node_encoder(features)
        scores = self.scorer(features).squeeze(-1)
        indices = scores.topk(self.top_k, dim=1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
        edges = mask.unsqueeze(2) & mask.unsqueeze(1)
        h = torch.bmm(self.adjacency.unsqueeze(0) * edges, h)
        attention = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        return self.regressor((h * attention.unsqueeze(-1)).sum(dim=1))
