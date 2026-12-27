"""Automatic-differentiation PDE residual formulations for Burgers, Navier-Stokes, Cavity, and Steady RANS.

All derivative calculations preserve physical units via explicit chain-rule scaling when inputs or
outputs are normalized, and avoid low-precision half-float truncation.
"""

from __future__ import annotations

from typing import Callable

import torch


def _grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    if not outputs.requires_grad:
        return torch.zeros_like(inputs)
    g = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    return g if g is not None else torch.zeros_like(inputs)


def burgers_pde_residual(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    t: torch.Tensor,
    nu: float,
) -> dict[str, torch.Tensor]:
    """1D viscous Burgers equation: u_t + u * u_x - nu * u_xx = 0."""
    x_req = x.detach().clone().requires_grad_(True)
    t_req = t.detach().clone().requires_grad_(True)
    u = model_fn(x_req, t_req)
    u_x = _grad(u, x_req)
    u_t = _grad(u, t_req)
    u_xx = _grad(u_x, x_req)
    residual = u_t + u * u_x - nu * u_xx
    return {"u": u, "u_x": u_x, "u_t": u_t, "u_xx": u_xx, "residual": residual}


def navier_stokes_2d_unsteady_residuals(
    model_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    nu: float,
    rho: float = 1.0,
) -> dict[str, torch.Tensor]:
    """2D incompressible unsteady Navier-Stokes residuals + vorticity.

    model_fn(x, y, t) -> tensor of shape (N, 3) containing [u, v, p].
    """
    x_req = x.detach().clone().requires_grad_(True)
    y_req = y.detach().clone().requires_grad_(True)
    t_req = t.detach().clone().requires_grad_(True)
    out = model_fn(x_req, y_req, t_req)
    u = out[:, 0:1]
    v = out[:, 1:2]
    p = out[:, 2:3]

    u_x = _grad(u, x_req)
    u_y = _grad(u, y_req)
    u_t = _grad(u, t_req)
    u_xx = _grad(u_x, x_req)
    u_yy = _grad(u_y, y_req)

    v_x = _grad(v, x_req)
    v_y = _grad(v, y_req)
    v_t = _grad(v, t_req)
    v_xx = _grad(v_x, x_req)
    v_yy = _grad(v_y, y_req)

    p_x = _grad(p, x_req)
    p_y = _grad(p, y_req)

    r_cont = u_x + v_y
    r_mom_x = u_t + u * u_x + v * u_y + p_x / rho - nu * (u_xx + u_yy)
    r_mom_y = v_t + u * v_x + v * v_y + p_y / rho - nu * (v_xx + v_yy)
    vorticity = v_x - u_y

    return {
        "u": u,
        "v": v,
        "p": p,
        "vorticity": vorticity,
        "r_cont": r_cont,
        "r_mom_x": r_mom_x,
        "r_mom_y": r_mom_y,
    }


def navier_stokes_2d_steady_residuals(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    nu: float,
    rho: float = 1.0,
) -> dict[str, torch.Tensor]:
    """2D steady incompressible Navier-Stokes residuals for lid-driven cavity."""
    x_req = x.detach().clone().requires_grad_(True)
    y_req = y.detach().clone().requires_grad_(True)
    out = model_fn(x_req, y_req)
    u = out[:, 0:1]
    v = out[:, 1:2]
    p = out[:, 2:3]

    u_x = _grad(u, x_req)
    u_y = _grad(u, y_req)
    u_xx = _grad(u_x, x_req)
    u_yy = _grad(u_y, y_req)

    v_x = _grad(v, x_req)
    v_y = _grad(v, y_req)
    v_xx = _grad(v_x, x_req)
    v_yy = _grad(v_y, y_req)

    p_x = _grad(p, x_req)
    p_y = _grad(p, y_req)

    r_cont = u_x + v_y
    r_mom_x = u * u_x + v * u_y + p_x / rho - nu * (u_xx + u_yy)
    r_mom_y = u * v_x + v * v_y + p_y / rho - nu * (v_xx + v_yy)
    return {
        "u": u,
        "v": v,
        "p": p,
        "vorticity": v_x - u_y,
        "r_cont": r_cont,
        "r_mom_x": r_mom_x,
        "r_mom_y": r_mom_y,
    }


def steady_rans_2d_residuals(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    nu_molecular: float = 1.562e-5,
) -> dict[str, torch.Tensor]:
    """Steady 2D incompressible RANS residuals with spatially varying turbulent viscosity.

    Inputs x_norm have shape (N, 8): [x, y, ux_inf, uy_inf, sdf, nx_out, ny_out, re_m] normalized.
    Outputs y_phys = [u, v, p_kinematic, nut] in physical units (p_kinematic = P/rho).

    Computes exact physical-space derivatives via chain rule using x_std[0:2] and y_std[0:4],
    and includes the grad(nut) . (grad(u) + grad(u)^T) variable-viscosity stress divergence.
    """
    x_in = x_norm.detach().clone().requires_grad_(True)
    y_hat = model(x_in)
    y_phys = y_hat * y_std + y_mean

    u = y_phys[:, 0:1]
    v = y_phys[:, 1:2]
    p = y_phys[:, 2:3]
    nut = torch.clamp(y_phys[:, 3:4], min=0.0)

    sx = x_std[0]
    sy = x_std[1]

    # First derivatives wrt normalized (x_hat, y_hat) converted to physical (x, y)
    gu = _grad(u, x_in)
    gv = _grad(v, x_in)
    gp = _grad(p, x_in)
    gnut = _grad(nut, x_in)

    u_x, u_y = gu[:, 0:1] / sx, gu[:, 1:2] / sy
    v_x, v_y = gv[:, 0:1] / sx, gv[:, 1:2] / sy
    p_x, p_y = gp[:, 0:1] / sx, gp[:, 1:2] / sy
    nut_x, nut_y = gnut[:, 0:1] / sx, gnut[:, 1:2] / sy

    # Second derivatives wrt physical (x, y)
    gu_x = _grad(u_x, x_in)
    gu_y = _grad(u_y, x_in)
    gv_x = _grad(v_x, x_in)
    gv_y = _grad(v_y, x_in)

    u_xx = gu_x[:, 0:1] / sx
    u_yy = gu_y[:, 1:2] / sy
    v_xx = gv_x[:, 0:1] / sx
    v_yy = gv_y[:, 1:2] / sy

    nu_eff = nu_molecular + nut
    r_cont = u_x + v_y
    r_mom_x = (
        u * u_x
        + v * u_y
        + p_x
        - nu_eff * (u_xx + u_yy)
        - 2.0 * nut_x * u_x
        - nut_y * (u_y + v_x)
    )
    r_mom_y = (
        u * v_x
        + v * v_y
        + p_y
        - nu_eff * (v_xx + v_yy)
        - nut_x * (u_y + v_x)
        - 2.0 * nut_y * v_y
    )
    return {
        "y_hat": y_hat,
        "y_phys": y_phys,
        "r_cont": r_cont,
        "r_mom_x": r_mom_x,
        "r_mom_y": r_mom_y,
        "vorticity": v_x - u_y,
    }
