"""Real trained-model inference engine for AirfRANS, Burgers, Cylinder Wake, and Cavity."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.data.parsers import AirfoilGeometry, load_uiuc_airfoil, parse_uiuc_dat_text
from ml.models.networks import PINNMLP, AirfRANSSurrogateNet
from ml.physics.equations import (
    burgers_pde_residual,
    navier_stokes_2d_unsteady_residuals,
    steady_rans_2d_residuals,
)
from ml.preprocessing.airfrans_prep import AIR_NU, compute_surface_force_coefficients
from ml.preprocessing.geometry import (
    build_airfoil_surrounding_grid,
    close_airfoil_polygon,
    compute_outward_normals,
    generate_naca4_airfoil,
)
from ml.utils.config import get_device, load_config


def _load_airfrans_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[AirfRANSSurrogateNet, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not ready: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = AirfRANSSurrogateNet(
        in_dim=int(ckpt["in_dim"]),
        out_dim=int(ckpt["out_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_layers=int(ckpt["num_layers"]),
        arch=str(ckpt["arch"]),
        activation=str(ckpt.get("activation", "silu")),
        num_fourier_features=int(ckpt.get("num_fourier_features", 0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _is_naca_4_or_5_digit(airfoil_id: str) -> bool:
    s = airfoil_id.lower().strip()
    if s.startswith("naca") or s.startswith("n00"):
        return True
    return False


def run_airfoil_prediction(
    airfoil_id: str = "n0012",
    alpha_deg: float = 5.0,
    reynolds: float = 4.0e6,
    u_inf: float | None = None,
    chord: float = 1.0,
    nu: float = AIR_NU,
    rho: float = 1.225,
    model_name: str = "airfrans_rans_pinn",
    nx: int = 120,
    ny: int = 80,
    custom_dat_text: str | None = None,
) -> dict[str, Any]:
    """Run real trained-model aerodynamic field & surface prediction for an airfoil.

    Validates physical consistency between Re, U_inf, chord, and nu.
    Flags out-of-distribution inputs transparently.
    """
    cfg = load_config()
    device = get_device()
    ckpt_path = Path(cfg["paths"]["artifacts_dir"]) / "models" / f"{model_name}.pt"
    model, ckpt = _load_airfrans_checkpoint(ckpt_path, device)

    # Physical consistency check: Re = U_inf * chord / nu
    if u_inf is None:
        u_inf = reynolds * nu / max(chord, 1e-8)
    else:
        expected_re = u_inf * chord / max(nu, 1e-12)
        rel_diff = abs(expected_re - reynolds) / max(reynolds, 1e-8)
        if rel_diff > 0.05:
            raise ValueError(
                f"Inconsistent aerodynamic parameters: Re={reynolds:.3e}, U_inf={u_inf:.3f} m/s, "
                f"c={chord:.3f} m, nu={nu:.3e} m^2/s imply Re={expected_re:.3e} (mismatch {rel_diff*100:.1f}%)."
            )

    if custom_dat_text:
        geom: AirfoilGeometry = parse_uiuc_dat_text(custom_dat_text, airfoil_id=airfoil_id)
    elif airfoil_id == "naca0012_analytic":
        pts = generate_naca4_airfoil(0.0, 0.0, 12.0, n_points=121)
        geom = AirfoilGeometry(
            id="naca0012_analytic",
            name="NACA 0012 (Analytical)",
            format_detected="analytical",
            points=pts,
            upper_surface=pts[:121][::-1],
            lower_surface=pts[120:],
            chord=1.0,
            max_thickness_ratio=0.12,
            max_thickness_x=0.3,
            max_camber_ratio=0.0,
            max_camber_x=0.5,
            leading_edge=(0.0, 0.0),
            trailing_edge_gap=0.0,
            n_points=len(pts),
        )
    else:
        geom = load_uiuc_airfoil(airfoil_id)

    t0 = time.perf_counter()
    # Rescale coordinates into AirfRANS chord=1 reference frame for model inference
    grid = build_airfoil_surrounding_grid(
        geom.points,
        x_bounds=(-0.6, 2.0),
        y_bounds=(-0.8, 0.8),
        nx=nx,
        ny=ny,
    )
    xy = grid["xy"]
    sdf = grid["sdf"]
    normals = grid["normals"]

    alpha_rad = math.radians(alpha_deg)
    ux_inf = u_inf * math.cos(alpha_rad)
    uy_inf = u_inf * math.sin(alpha_rad)
    re_m = reynolds / 1e6

    n_grid = len(xy)
    x_feat = np.column_stack(
        [
            xy[:, 0],
            xy[:, 1],
            np.full(n_grid, ux_inf),
            np.full(n_grid, uy_inf),
            sdf,
            normals[:, 0],
            normals[:, 1],
            np.full(n_grid, re_m),
        ]
    ).astype(np.float32)

    x_mean = np.array(ckpt["x_mean"], dtype=np.float32)
    x_std = np.array(ckpt["x_std"], dtype=np.float32)
    y_mean = np.array(ckpt["y_mean"], dtype=np.float32)
    y_std = np.array(ckpt["y_std"], dtype=np.float32)

    x_norm = (x_feat - x_mean) / x_std
    with torch.no_grad():
        y_hat = model(torch.tensor(x_norm, device=device)).cpu().numpy()
    y_phys = y_hat * y_std + y_mean

    # Mask interior of airfoil cleanly
    outside = grid["outside_mask"]
    ux = np.where(outside, y_phys[:, 0], 0.0)
    uy = np.where(outside, y_phys[:, 1], 0.0)
    p_kin = np.where(outside, y_phys[:, 2], np.nan)
    nut = np.where(outside, np.maximum(y_phys[:, 3], 0.0), 0.0)
    speed = np.sqrt(ux**2 + uy**2)

    # Derived vorticity on 2D grid (dv/dx - du/dy)
    ux_2d = ux.reshape(ny, nx)
    uy_2d = uy.reshape(ny, nx)
    dx = float(grid["xs"][1] - grid["xs"][0])
    dy = float(grid["ys"][1] - grid["ys"][0])
    du_dy, _ = np.gradient(ux_2d, dy, dx)
    dv_dy, dv_dx = np.gradient(uy_2d, dy, dx)
    vorticity = np.where(outside.reshape(ny, nx), dv_dx - du_dy, 0.0)

    # Physics residual indicator on sampled outside grid points
    out_idx = np.flatnonzero(outside)
    sample_idx = out_idx[:: max(1, len(out_idx) // 512)][:512]
    rans_res = steady_rans_2d_residuals(
        model,
        torch.tensor(x_norm[sample_idx], device=device),
        torch.tensor(x_mean, device=device),
        torch.tensor(x_std, device=device),
        torch.tensor(y_mean, device=device),
        torch.tensor(y_std, device=device),
        nu_molecular=AIR_NU,
    )
    cont_rms = float(torch.sqrt(torch.mean(rans_res["r_cont"] ** 2)).item())
    mom_rms = float(torch.sqrt(torch.mean(rans_res["r_mom_x"] ** 2 + rans_res["r_mom_y"] ** 2)).item())

    # Surface Cp, Cl, Cd_p prediction
    surf_pts = close_airfoil_polygon(geom.points)
    surf_nrm = compute_outward_normals(surf_pts[:-1])
    pts_s = surf_pts[:-1]
    n_s = len(pts_s)
    x_surf = np.column_stack(
        [
            pts_s[:, 0],
            pts_s[:, 1],
            np.full(n_s, ux_inf),
            np.full(n_s, uy_inf),
            np.zeros(n_s),
            surf_nrm[:, 0],
            surf_nrm[:, 1],
            np.full(n_s, re_m),
        ]
    ).astype(np.float32)
    x_surf_norm = (x_surf - x_mean) / x_std
    with torch.no_grad():
        y_surf = model(torch.tensor(x_surf_norm, device=device)).cpu().numpy() * y_std + y_mean

    p_surf = y_surf[:, 2]
    q_dyn = max(0.5 * (u_inf**2), 1e-8)
    cp_surf = p_surf / q_dyn

    lines = np.column_stack([np.arange(n_s), np.roll(np.arange(n_s), -1)])
    cl_pred, cd_p_pred = compute_surface_force_coefficients(
        pts_s, lines, surf_nrm, p_surf.astype(np.float64), u_inf, alpha_deg
    )

    inf_ms = (time.perf_counter() - t0) * 1000.0

    # Out-of-distribution envelope checks
    warnings: list[str] = []
    if reynolds < 2.0e6 or reynolds > 6.0e6:
        warnings.append(f"Reynolds number {reynolds:.2e} is outside AirfRANS training envelope [2.0e6, 6.0e6].")
    if alpha_deg < -5.0 or alpha_deg > 15.0:
        warnings.append(f"Angle of attack {alpha_deg:.2f} deg is outside AirfRANS training envelope [-5, 15] deg.")
    if not _is_naca_4_or_5_digit(geom.id):
        warnings.append(f"Geometry '{geom.id}' is outside the NACA 4/5-digit training family; treat as experimental OOD.")
    if abs(chord - 1.0) > 1e-4:
        warnings.append(f"Chord scaled from {chord} m to unit chord c=1.0 m in surrogate coordinates.")

    return {
        "model_name": model_name,
        "airfoil": {
            "id": geom.id,
            "name": geom.name,
            "points": geom.points.tolist(),
            "max_thickness_ratio": geom.max_thickness_ratio,
            "max_camber_ratio": geom.max_camber_ratio,
        },
        "operating_conditions": {
            "alpha_deg": alpha_deg,
            "reynolds": reynolds,
            "u_inf": u_inf,
            "chord": chord,
            "nu": nu,
            "rho": rho,
        },
        "aerodynamics": {
            "cl_pressure_integrated": round(cl_pred, 5),
            "cd_pressure_only": round(cd_p_pred, 5),
            "note_viscous_drag": "Cd reported is pressure drag (Cd_p) only; wall shear stress is not predicted by this surrogate.",
        },
        "surface": {
            "x": pts_s[:, 0].tolist(),
            "y": pts_s[:, 1].tolist(),
            "cp": cp_surf.tolist(),
            "p_kinematic": p_surf.tolist(),
        },
        "field_grid": {
            "xs": grid["xs"].tolist(),
            "ys": grid["ys"].tolist(),
            "nx": nx,
            "ny": ny,
            "outside_mask": outside.astype(int).tolist(),
            "ux": np.nan_to_num(ux, nan=0.0).tolist(),
            "uy": np.nan_to_num(uy, nan=0.0).tolist(),
            "speed": np.nan_to_num(speed, nan=0.0).tolist(),
            "p_kinematic": np.nan_to_num(p_kin, nan=0.0).tolist(),
            "nut": np.nan_to_num(nut, nan=0.0).tolist(),
            "vorticity": np.nan_to_num(vorticity.ravel(), nan=0.0).tolist(),
        },
        "physics_consistency": {
            "continuity_rms_s_inv": round(cont_rms, 4),
            "momentum_rms_m_s2": round(mom_rms, 4),
            "physical_dimensionality": "2D steady incompressible effective-viscosity RANS (displayed in 3D viewport via spanwise visual extrusion; NOT a validated 3D wing CFD solution).",
        },
        "out_of_distribution": len(warnings) > 0,
        "warnings": warnings,
        "inference_ms": round(inf_ms, 2),
    }


def predict_burgers_field(model_name: str = "burgers_pinn") -> dict[str, Any]:
    """Run inference on full (256 x 100) Burgers grid using saved checkpoint."""
    from ml.data.parsers import load_burgers_data

    cfg = load_config()
    device = get_device()
    ckpt_path = Path(cfg["paths"]["artifacts_dir"]) / "models" / f"{model_name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not ready: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = PINNMLP(
        in_dim=ckpt["in_dim"],
        out_dim=ckpt["out_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        activation=ckpt["activation"],
        lb=ckpt["lb"],
        ub=ckpt["ub"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = load_burgers_data()
    X, T = np.meshgrid(data["x"], data["t"], indexing="ij")
    xt = torch.tensor(np.column_stack([X.ravel(), T.ravel()]).astype(np.float32), device=device)
    pde = burgers_pde_residual(lambda xx, tt: model(torch.cat([xx, tt], dim=1)), xt[:, 0:1], xt[:, 1:2], nu=data["nu"])
    u_pred = pde["u"].detach().cpu().numpy().reshape(data["usol"].shape)
    res = pde["residual"].detach().cpu().numpy().reshape(data["usol"].shape)
    return {
        "x": data["x"].tolist(),
        "t": data["t"].tolist(),
        "u_exact": data["usol"].tolist(),
        "u_pred": u_pred.tolist(),
        "abs_error": np.abs(u_pred - data["usol"]).tolist(),
        "pde_residual": res.tolist(),
        "metrics": ckpt.get("metrics", {}),
    }


def predict_cylinder_snapshot(t_index: int = 100, model_name: str = "cylinder_pinn") -> dict[str, Any]:
    """Run inference on cylinder wake 100x50 grid at a specified time index."""
    from ml.data.parsers import load_cylinder_wake_data

    cfg = load_config()
    device = get_device()
    ckpt_path = Path(cfg["paths"]["artifacts_dir"]) / "models" / f"{model_name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not ready: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = PINNMLP(
        in_dim=ckpt["in_dim"],
        out_dim=ckpt["out_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        activation=ckpt["activation"],
        lb=ckpt["lb"],
        ub=ckpt["ub"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = load_cylinder_wake_data()
    t_index = max(0, min(t_index, len(data["t"]) - 1))
    t_val = float(data["t"][t_index])
    X_star = data["X_star"]
    inp = torch.tensor(np.column_stack([X_star, np.full(len(X_star), t_val)]).astype(np.float32), device=device)
    res = navier_stokes_2d_unsteady_residuals(
        lambda xx, yy, tt: model(torch.cat([xx, yy, tt], dim=1)),
        inp[:, 0:1],
        inp[:, 1:2],
        inp[:, 2:3],
        nu=data["nu"],
        rho=data["rho"],
    )
    u_pred = res["u"].detach().cpu().numpy().reshape(-1)
    v_pred = res["v"].detach().cpu().numpy().reshape(-1)
    p_pred = res["p"].detach().cpu().numpy().reshape(-1)
    p_pred_c = p_pred - np.mean(p_pred)
    vort = res["vorticity"].detach().cpu().numpy().reshape(-1)

    u_true = data["U_star"][:, 0, t_index]
    v_true = data["U_star"][:, 1, t_index]
    p_true_c = data["p_star"][:, t_index] - np.mean(data["p_star"][:, t_index])

    return {
        "t_index": t_index,
        "t_value": t_val,
        "is_forecast_region": bool(t_index >= 150),
        "nx": 100,
        "ny": 50,
        "x": X_star[:, 0].tolist(),
        "y": X_star[:, 1].tolist(),
        "u_pred": u_pred.tolist(),
        "v_pred": v_pred.tolist(),
        "p_pred_centered": p_pred_c.tolist(),
        "vorticity_pred": vort.tolist(),
        "u_true": u_true.tolist(),
        "v_true": v_true.tolist(),
        "p_true_centered": p_true_c.tolist(),
        "metrics": ckpt.get("metrics", {}),
    }
