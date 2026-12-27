"""Module B: 2D Unsteady Incompressible Cylinder Wake Baseline ANN & Navier-Stokes PINN."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.data.parsers import load_cylinder_wake_data
from ml.models.networks import PINNMLP
from ml.physics.equations import navier_stokes_2d_unsteady_residuals
from ml.utils.config import get_device, load_config, set_seed


def _field_metrics(pred: np.ndarray, target: np.ndarray, zero_mean_gauge: bool = False) -> dict[str, float]:
    if zero_mean_gauge:
        pred = pred - np.mean(pred)
        target = target - np.mean(target)
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(target)), 1e-12))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    r2 = float(1.0 - np.sum(diff**2) / max(ss_tot, 1e-12))
    return {"mae": mae, "rmse": rmse, "rel_l2": rel_l2, "r2": r2}


def train_cylinder_suite(
    mode: str = "standard",
    seed: int = 42,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train ANN baseline and 2D Navier-Stokes PINN on Raissi et al. cylinder wake data."""
    set_seed(seed)
    cfg = load_config()
    t_cfg = cfg["training"]["cylinder"][mode]
    device = get_device()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "models").mkdir(parents=True, exist_ok=True)
    (artifacts / "metrics").mkdir(parents=True, exist_ok=True)
    (artifacts / "plots").mkdir(parents=True, exist_ok=True)

    data = load_cylinder_wake_data()
    X_star = data["X_star"]  # (5000, 2)
    t_arr = data["t"]        # (200,)
    U_star = data["U_star"]  # (5000, 2, 200)
    p_star = data["p_star"]  # (5000, 200)
    nu = data["nu"]
    rho = data["rho"]

    # Temporal split:
    # Train: t_idx 0..149 (t <= 14.9) -> sparse random space-time samples (max n_data)
    # Reconstruction Eval: unseen spatial points within t_idx 0..149
    # Temporal Holdout / Forecast Eval: t_idx 150..199 (t >= 15.0)
    n_pts = len(X_star)
    n_t_train = 150
    rng = np.random.default_rng(seed)

    # Hold out 1000 spatial points for pure spatial reconstruction test even inside train time window
    perm_pts = rng.permutation(n_pts)
    train_pt_pool = perm_pts[:4000]
    recon_pt_pool = perm_pts[4000:]

    # Build sparse training observations from train_pt_pool x t_idx[0:150]
    n_data = min(t_cfg["n_data"], len(train_pt_pool) * n_t_train)
    sel_p = rng.choice(train_pt_pool, size=n_data, replace=True)
    sel_t = rng.integers(0, n_t_train, size=n_data)

    x_tr = np.column_stack([X_star[sel_p, 0], X_star[sel_p, 1], t_arr[sel_t]]).astype(np.float32)
    y_tr = np.column_stack(
        [U_star[sel_p, 0, sel_t], U_star[sel_p, 1, sel_t], p_star[sel_p, sel_t]]
    ).astype(np.float32)

    lb = [float(X_star[:, 0].min()), float(X_star[:, 1].min()), float(t_arr.min())]
    ub = [float(X_star[:, 0].max()), float(X_star[:, 1].max()), float(t_arr.max())]

    x_tr_t = torch.tensor(x_tr, device=device)
    y_tr_t = torch.tensor(y_tr, device=device)

    # Collocation points inside training time window [0, t_arr[149]]
    n_col = t_cfg["n_collocation"]
    col_x = rng.uniform(lb[0], ub[0], size=(n_col, 1)).astype(np.float32)
    col_y = rng.uniform(lb[1], ub[1], size=(n_col, 1)).astype(np.float32)
    col_t = rng.uniform(lb[2], float(t_arr[n_t_train - 1]), size=(n_col, 1)).astype(np.float32)
    col_x_t = torch.tensor(col_x, device=device)
    col_y_t = torch.tensor(col_y, device=device)
    col_t_t = torch.tensor(col_t, device=device)

    def _eval_split(model: torch.nn.Module, pt_indices: np.ndarray, t_indices: np.ndarray) -> dict[str, Any]:
        pts_grid = np.repeat(X_star[pt_indices], len(t_indices), axis=0)
        ts_grid = np.tile(t_arr[t_indices], len(pt_indices))[:, None]
        inp = torch.tensor(np.hstack([pts_grid, ts_grid]).astype(np.float32), device=device)
        preds = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(inp), 32768):
                preds.append(model(inp[s : s + 32768]).cpu().numpy())
        pred_arr = np.vstack(preds)
        u_true = U_star[pt_indices][:, 0, :][:, t_indices].reshape(-1)
        v_true = U_star[pt_indices][:, 1, :][:, t_indices].reshape(-1)
        p_true = p_star[pt_indices][:, t_indices].reshape(-1)
        return {
            "u": _field_metrics(pred_arr[:, 0], u_true),
            "v": _field_metrics(pred_arr[:, 1], v_true),
            "p_gauge_centered": _field_metrics(pred_arr[:, 2], p_true, zero_mean_gauge=True),
        }

    def _train_model(is_pinn: bool, tag: str) -> dict[str, Any]:
        model = PINNMLP(
            in_dim=3,
            out_dim=3,
            hidden_dim=t_cfg["hidden_dim"],
            num_layers=t_cfg["num_layers"],
            activation="tanh",
            lb=lb,
            ub=ub,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=t_cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_cfg["epochs"], eta_min=5e-5)

        history: list[dict[str, float]] = []
        t0 = time.perf_counter()
        batch_sz = min(4096, len(x_tr_t))

        for epoch in range(1, t_cfg["epochs"] + 1):
            model.train()
            b_idx = torch.randint(0, len(x_tr_t), (batch_sz,), device=device)
            opt.zero_grad()
            pred_d = model(x_tr_t[b_idx])
            loss_data = torch.mean((pred_d - y_tr_t[b_idx]) ** 2)

            if is_pinn:
                c_idx = torch.randint(0, len(col_x_t), (min(4096, len(col_x_t)),), device=device)
                res = navier_stokes_2d_unsteady_residuals(
                    lambda xx, yy, tt: model(torch.cat([xx, yy, tt], dim=1)),
                    col_x_t[c_idx],
                    col_y_t[c_idx],
                    col_t_t[c_idx],
                    nu=nu,
                    rho=rho,
                )
                loss_pde = torch.mean(res["r_cont"] ** 2 + res["r_mom_x"] ** 2 + res["r_mom_y"] ** 2)
                loss = loss_data + 0.2 * loss_pde
            else:
                loss_pde = torch.tensor(0.0, device=device)
                loss = loss_data

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            if epoch % max(1, t_cfg["epochs"] // 15) == 0 or epoch == 1 or epoch == t_cfg["epochs"]:
                rec = {
                    "epoch": epoch,
                    "total_loss": float(loss.item()),
                    "data_loss": float(loss_data.item()),
                    "pde_loss": float(loss_pde.item()),
                }
                history.append(rec)
                if progress_cb:
                    progress_cb({"model": tag, **rec})

        duration = time.perf_counter() - t0
        # Evaluate sparse spatial reconstruction (unseen spatial points in t<15)
        recon_t_idx = np.arange(0, n_t_train, 5)
        recon_metrics = _eval_split(model, recon_pt_pool, recon_t_idx)
        # Evaluate temporal forecasting (all spatial points in t>=15)
        forecast_t_idx = np.arange(n_t_train, len(t_arr), 5)
        forecast_metrics = _eval_split(model, np.arange(n_pts), forecast_t_idx)

        # Evaluate PDE residuals at 2000 interior points
        eval_res = navier_stokes_2d_unsteady_residuals(
            lambda xx, yy, tt: model(torch.cat([xx, yy, tt], dim=1)),
            col_x_t[:2000],
            col_y_t[:2000],
            col_t_t[:2000],
            nu=nu,
            rho=rho,
        )
        cont_mse = float(torch.mean(eval_res["r_cont"] ** 2).item())
        mom_mse = float(torch.mean(eval_res["r_mom_x"] ** 2 + eval_res["r_mom_y"] ** 2).item())

        # Snapshot prediction at t_idx = 100 (t = 10.0) and t_idx = 180 (forecast t = 18.0)
        t_snap = 100
        inp_snap = torch.tensor(
            np.column_stack([X_star, np.full(n_pts, t_arr[t_snap])]).astype(np.float32),
            device=device,
        )
        t_inf0 = time.perf_counter()
        res_snap = navier_stokes_2d_unsteady_residuals(
            lambda xx, yy, tt: model(torch.cat([xx, yy, tt], dim=1)),
            inp_snap[:, 0:1],
            inp_snap[:, 1:2],
            inp_snap[:, 2:3],
            nu=nu,
            rho=rho,
        )
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        snap_out = {
            "u": res_snap["u"].detach().cpu().numpy().reshape(-1),
            "v": res_snap["v"].detach().cpu().numpy().reshape(-1),
            "p": res_snap["p"].detach().cpu().numpy().reshape(-1),
            "vorticity": res_snap["vorticity"].detach().cpu().numpy().reshape(-1),
        }

        ckpt_path = artifacts / "models" / f"{tag}.pt"
        metrics_payload = {
            "spatial_reconstruction": recon_metrics,
            "temporal_forecast": forecast_metrics,
            "continuity_residual_mse": cont_mse,
            "momentum_residual_mse": mom_mse,
            "train_seconds": round(duration, 3),
            "inference_ms": round(inf_ms, 3),
            "param_count": int(sum(p.numel() for p in model.parameters())),
        }
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "arch": "PINNMLP",
                "in_dim": 3,
                "out_dim": 3,
                "hidden_dim": t_cfg["hidden_dim"],
                "num_layers": t_cfg["num_layers"],
                "activation": "tanh",
                "lb": lb,
                "ub": ub,
                "nu": nu,
                "rho": rho,
                "reynolds": 100.0,
                "mode": mode,
                "seed": seed,
                "metrics": metrics_payload,
            },
            ckpt_path,
        )
        return {"metrics": metrics_payload, "history": history, "snap": snap_out, "checkpoint": str(ckpt_path)}

    res_base = _train_model(is_pinn=False, tag="cylinder_baseline")
    res_pinn = _train_model(is_pinn=True, tag="cylinder_pinn")

    # Contour comparison plot at t=10.0 (idx 100) on 100x50 wake grid
    nx, ny = 100, 50
    x_u = X_star[:, 0].reshape(ny, nx)
    y_u = X_star[:, 1].reshape(ny, nx)
    u_ref = U_star[:, 0, 100].reshape(ny, nx)
    p_ref = (p_star[:, 100] - np.mean(p_star[:, 100])).reshape(ny, nx)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=150)

    c0 = axes[0, 0].contourf(x_u, y_u, u_ref, levels=30, cmap="RdBu_r")
    axes[0, 0].set_title("Exact Wake u (t=10.0)")
    fig.colorbar(c0, ax=axes[0, 0])

    c1 = axes[0, 1].contourf(x_u, y_u, res_pinn["snap"]["u"].reshape(ny, nx), levels=30, cmap="RdBu_r")
    axes[0, 1].set_title(f"PINN u (Recon L2={res_pinn['metrics']['spatial_reconstruction']['u']['rel_l2']:.4f})")
    fig.colorbar(c1, ax=axes[0, 1])

    c2 = axes[0, 2].contourf(x_u, y_u, res_pinn["snap"]["vorticity"].reshape(ny, nx), levels=30, cmap="coolwarm")
    axes[0, 2].set_title("PINN Derived Vorticity (v_x - u_y)")
    fig.colorbar(c2, ax=axes[0, 2])

    p_pinn_c = res_pinn["snap"]["p"] - np.mean(res_pinn["snap"]["p"])
    c3 = axes[1, 0].contourf(x_u, y_u, p_ref, levels=30, cmap="viridis")
    axes[1, 0].set_title("Exact Gauge-Centered Pressure p")
    fig.colorbar(c3, ax=axes[1, 0])

    c4 = axes[1, 1].contourf(x_u, y_u, p_pinn_c.reshape(ny, nx), levels=30, cmap="viridis")
    axes[1, 1].set_title(f"PINN p (Recon L2={res_pinn['metrics']['spatial_reconstruction']['p_gauge_centered']['rel_l2']:.4f})")
    fig.colorbar(c4, ax=axes[1, 1])

    err_p = np.abs(p_pinn_c.reshape(ny, nx) - p_ref)
    c5 = axes[1, 2].contourf(x_u, y_u, err_p, levels=30, cmap="inferno")
    axes[1, 2].set_title("PINN Pressure |Error|")
    fig.colorbar(c5, ax=axes[1, 2])

    for ax in axes.ravel():
        ax.set_xlabel("x/D")
        ax.set_ylabel("y/D")
    fig.tight_layout()
    plot_path = artifacts / "plots" / "cylinder_wake_comparison.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "module": "cylinder_wake_2d",
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "train_time_window": [0.0, float(t_arr[n_t_train - 1])],
        "forecast_time_window": [float(t_arr[n_t_train]), float(t_arr[-1])],
        "baseline": {**res_base["metrics"], "checkpoint": res_base["checkpoint"], "history": res_base["history"]},
        "pinn": {**res_pinn["metrics"], "checkpoint": res_pinn["checkpoint"], "history": res_pinn["history"]},
        "plot_path": str(plot_path),
    }
    with (artifacts / "metrics" / "cylinder_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else "standard"
    out = train_cylinder_suite(mode=m)
    print(json.dumps({"baseline": out["baseline"]["spatial_reconstruction"], "pinn": out["pinn"]["spatial_reconstruction"]}, indent=2))
