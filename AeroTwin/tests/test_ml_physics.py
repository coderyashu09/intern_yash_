"""Tests for physics PDE operators, manufactured analytical solutions, and model forward/ckpt."""

from __future__ import annotations

import torch

from ml.models.networks import PINNMLP, AirfRANSSurrogateNet
from ml.physics.equations import (
    burgers_pde_residual,
    navier_stokes_2d_steady_residuals,
    navier_stokes_2d_unsteady_residuals,
    steady_rans_2d_residuals,
)


def test_burgers_manufactured_solution():
    # u(x, t) = x + 2*t -> u_t = 2, u_x = 1, u_xx = 0 -> residual = 2 + (x + 2t)*1 - 0 = x + 2t + 2
    x = torch.tensor([[0.5], [-0.2]], dtype=torch.float32)
    t = torch.tensor([[0.1], [0.4]], dtype=torch.float32)
    res = burgers_pde_residual(lambda xx, tt: xx + 2.0 * tt, x, t, nu=0.01)
    expected = x + 2.0 * t + 2.0
    assert torch.allclose(res["residual"], expected, atol=1e-5)


def test_taylor_green_steady_navier_stokes_residual():
    # Exact 2D steady divergence-free Taylor-Green-like check for u=cos(x)sin(y), v=-sin(x)cos(y), p=-0.25*(cos(2x)+cos(2y))
    # With nu=0 (Euler) continuity=0 and momentum=0; with nu>0 residual = -nu*(nabla^2 u) = 2*nu*u
    nu = 0.01
    x = torch.tensor([[0.3], [0.7]], dtype=torch.float32)
    y = torch.tensor([[0.4], [0.8]], dtype=torch.float32)

    def _tg(xx: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
        u = torch.cos(xx) * torch.sin(yy)
        v = -torch.sin(xx) * torch.cos(yy)
        p = -0.25 * (torch.cos(2.0 * xx) + torch.cos(2.0 * yy))
        return torch.cat([u, v, p], dim=1)

    res = navier_stokes_2d_steady_residuals(_tg, x, y, nu=nu, rho=1.0)
    assert torch.allclose(res["r_cont"], torch.zeros_like(x), atol=1e-6)
    # nabla^2 u = -2 u -> -nu * nabla^2 u = 2 * nu * u
    expected_mx = 2.0 * nu * torch.cos(x) * torch.sin(y)
    assert torch.allclose(res["r_mom_x"], expected_mx, atol=1e-5)


def test_unsteady_ns_and_steady_rans_forward_and_chain_rule():
    m_cyl = PINNMLP(3, 3, hidden_dim=16, num_layers=3)
    x = torch.randn(10, 1)
    y = torch.randn(10, 1)
    t = torch.randn(10, 1)
    res_ns = navier_stokes_2d_unsteady_residuals(
        lambda xx, yy, tt: m_cyl(torch.cat([xx, yy, tt], dim=1)),
        x,
        y,
        t,
        nu=0.01,
    )
    assert res_ns["r_cont"].shape == (10, 1)
    assert res_ns["vorticity"].shape == (10, 1)

    net = AirfRANSSurrogateNet(in_dim=8, out_dim=4, hidden_dim=32, num_layers=3, arch="rans_resnet")
    xb = torch.randn(12, 8)
    x_mean = torch.zeros(8)
    x_std = torch.ones(8) * 2.0
    y_mean = torch.zeros(4)
    y_std = torch.ones(4) * 5.0
    res_rans = steady_rans_2d_residuals(net, xb, x_mean, x_std, y_mean, y_std)
    assert res_rans["r_cont"].shape == (12, 1)
    assert res_rans["r_mom_x"].shape == (12, 1)
    assert torch.isfinite(res_rans["r_mom_y"]).all()
