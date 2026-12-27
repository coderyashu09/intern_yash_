"""Neural network architectures for AeroTwin PINNs and aerodynamic surrogates."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """Return smooth activation suitable for automatic differentiation."""
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "sin":
        return SinActivation()
    raise ValueError(f"Unsupported activation: {name}")


class SinActivation(nn.Module):
    """Smooth periodic activation (SIREN-style)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class PINNMLP(nn.Module):
    """Smooth coordinate-normalized MLP with Xavier initialization for PDE PINNs."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 5,
        activation: str = "tanh",
        lb: list[float] | None = None,
        ub: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        if lb is not None and ub is not None:
            lb_t = torch.tensor(lb, dtype=torch.float32)
            ub_t = torch.tensor(ub, dtype=torch.float32)
        else:
            lb_t = torch.zeros(in_dim, dtype=torch.float32)
            ub_t = torch.ones(in_dim, dtype=torch.float32)
        self.register_buffer("lb", lb_t)
        self.register_buffer("ub", ub_t)
        self.use_bounds = lb is not None and ub is not None

        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(num_layers - 1):
            lin = nn.Linear(dim, hidden_dim)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(get_activation(activation))
            dim = hidden_dim
        out_lin = nn.Linear(dim, out_dim)
        nn.init.xavier_uniform_(out_lin.weight)
        nn.init.zeros_(out_lin.bias)
        layers.append(out_lin)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_bounds:
            span = torch.clamp(self.ub - self.lb, min=1e-8)
            x = 2.0 * (x - self.lb) / span - 1.0
        return self.net(x)


class ResidualBlock(nn.Module):
    """Smooth residual block for aerodynamic surrogate models."""

    def __init__(self, dim: int, activation: str = "silu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = get_activation(activation)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        return self.act(x + h)


class AirfRANSSurrogateNet(nn.Module):
    """Aerodynamic field surrogate supporting baseline MLP and Fourier-ResNet PINN."""

    def __init__(
        self,
        in_dim: int = 8,
        out_dim: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 6,
        arch: Literal["mlp_baseline", "rans_resnet"] = "rans_resnet",
        activation: str = "silu",
        num_fourier_features: int = 32,
        fourier_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.in_dim = in_dim
        self.out_dim = out_dim

        if arch == "rans_resnet" and num_fourier_features > 0:
            # Apply random Fourier features to spatial + sdf coords [x, y, sdf] (indices 0, 1, 4)
            b_mat = torch.randn(3, num_fourier_features) * fourier_scale
            self.register_buffer("fourier_b", b_mat)
            eff_in_dim = in_dim + 2 * num_fourier_features
        else:
            self.register_buffer("fourier_b", torch.empty(0))
            eff_in_dim = in_dim

        if arch == "mlp_baseline":
            layers: list[nn.Module] = []
            d = eff_in_dim
            for _ in range(num_layers - 1):
                lin = nn.Linear(d, hidden_dim)
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
                layers.append(lin)
                layers.append(get_activation(activation))
                d = hidden_dim
            out_lin = nn.Linear(d, out_dim)
            nn.init.xavier_uniform_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            layers.append(out_lin)
            self.net = nn.Sequential(*layers)
        else:
            self.stem = nn.Sequential(
                nn.Linear(eff_in_dim, hidden_dim),
                get_activation(activation),
            )
            n_blocks = max(2, (num_layers - 2) // 2 + 1)
            self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, activation) for _ in range(n_blocks)])
            self.head = nn.Linear(hidden_dim, out_dim)
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier_b.numel() > 0:
            spatial = x[:, [0, 1, 4]]
            proj = (2.0 * math.pi) * (spatial @ self.fourier_b)
            x_in = torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)
        else:
            x_in = x

        if self.arch == "mlp_baseline":
            return self.net(x_in)
        h = self.stem(x_in)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)
