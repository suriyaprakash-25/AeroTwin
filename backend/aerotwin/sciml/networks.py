"""Neural network architectures for Physics-Informed Neural Networks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ThermalPINNNet(nn.Module):
    """Smooth Tanh MLP predicting scalar temperature T(x, y, z, t) in Kelvin."""

    def __init__(
        self,
        in_features: int = 4,
        hidden_layers: int = 4,
        hidden_width: int = 64,
        base_temp_k: float = 300.0,
        temp_scale_k: float = 850.0,
    ) -> None:
        super().__init__()
        self._base_temp_k = float(base_temp_k)
        self._temp_scale_k = float(max(1.0, temp_scale_k))

        layers: list[nn.Module] = [nn.Linear(in_features, hidden_width), nn.Tanh()]
        for _ in range(max(1, hidden_layers - 1)):
            layers.append(nn.Linear(hidden_width, hidden_width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_width, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        raw = self.net(coords_xyzt)
        return self._base_temp_k + self._temp_scale_k * raw


class FourierFeaturePINNNet(nn.Module):
    """Random Fourier Feature PINN mitigating spectral bias on steep thermal gradients."""

    def __init__(
        self,
        in_features: int = 4,
        mapping_size: int = 32,
        scale: float = 2.5,
        hidden_layers: int = 4,
        hidden_width: int = 64,
        base_temp_k: float = 300.0,
        temp_scale_k: float = 850.0,
    ) -> None:
        super().__init__()
        self._base_temp_k = float(base_temp_k)
        self._temp_scale_k = float(max(1.0, temp_scale_k))
        b_mat = torch.randn((in_features, mapping_size), dtype=torch.float32) * scale
        self.register_buffer("B", b_mat)

        embedded_dim = mapping_size * 2
        layers: list[nn.Module] = [nn.Linear(embedded_dim, hidden_width), nn.Tanh()]
        for _ in range(max(1, hidden_layers - 1)):
            layers.append(nn.Linear(hidden_width, hidden_width))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * (coords_xyzt @ self.B)
        features = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self._base_temp_k + self._temp_scale_k * self.net(features)
