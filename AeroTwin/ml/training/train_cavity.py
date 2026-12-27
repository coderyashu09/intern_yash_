"""Module D: 2D Steady Incompressible Lid-Driven Cavity PINN & Ghia et al. (1982) Benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.data.parsers import load_ghia_cavity_data
from ml.models.networks import PINNMLP
from ml.physics.equations import navier_stokes_2d_steady_residuals
from ml.utils.config import get_device, load_config, set_seed


def train_cavity_suite(reynolds_list: list[int] | None = None, seed: int = 42) -> dict[str, Any]:
    """Train 2D steady Navier-Stokes PINNs on [0,1]^2 cavity and validate against Ghia (1982)."""
    set_seed(seed)
    cfg = load_config()
    c_cfg = cfg["training"]["cavity"]["standard"]
    if reynolds_list is None:
        reynolds_list = [100, 1000]
    device = get_device()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "models").mkdir(parents=True, exist_ok=True)
    (artifacts / "metrics").mkdir(parents=True, exist_ok=True)
    (artifacts / "plots").mkdir(parents=True, exist_ok=True)

    ghia = load_ghia_cavity_data()
    rng = np.random.default_rng(seed)

    results: dict[str, Any] = {}
    for re_val in reynolds_list:
        nu = 1.0 / float(re_val)
        model = PINNMLP(
            in_dim=2,
            out_dim=3,
            hidden_dim=c_cfg["hidden_dim"],
            num_layers=c_cfg["num_layers"],
            activation="tanh",
            lb=[0.0, 0.0],
            ub=[1.0, 1.0],
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=c_cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c_cfg["epochs"], eta_min=5e-5)

        n_bc = c_cfg["n_bc"] // 4
        # Stationary walls (bottom, left, right)
        s_pts = np.linspace(0.0, 1.0, n_bc, dtype=np.float32)
        bc_bot = np.column_stack([s_pts, np.zeros_like(s_pts)])
        bc_left = np.column_stack([np.zeros_like(s_pts), s_pts])
        bc_right = np.column_stack([np.ones_like(s_pts), s_pts])
        bc_stat = torch.tensor(np.vstack([bc_bot, bc_left, bc_right]), device=device)

        # Moving top lid with smooth corner ramp over 0.02 width to handle corner discontinuity cleanly
        x_top = np.linspace(0.0, 1.0, n_bc, dtype=np.float32)
        u_top = np.where(
            x_top < 0.02,
            x_top / 0.02,
            np.where(x_top > 0.98, (1.0 - x_top) / 0.02, 1.0),
        ).astype(np.float32)
        bc_top = torch.tensor(np.column_stack([x_top, np.ones_like(x_top)]), device=device)
        u_top_t = torch.tensor(u_top[:, None], device=device)

        p_anchor = torch.tensor([[0.5, 0.0]], dtype=torch.float32, device=device)
        n_col = c_cfg["n_collocation"]
        col_xy = rng.uniform(0.005, 0.995, size=(n_col, 2)).astype(np.float32)
        col_x_t = torch.tensor(col_xy[:, 0:1], device=device)
        col_y_t = torch.tensor(col_xy[:, 1:2], device=device)

        t0 = time.perf_counter()
        history = []
        for epoch in range(1, c_cfg["epochs"] + 1):
            opt.zero_grad()
            out_stat = model(bc_stat)
            loss_stat = torch.mean(out_stat[:, 0:2] ** 2)

            out_top = model(bc_top)
            loss_top = torch.mean((out_top[:, 0:1] - u_top_t) ** 2 + out_top[:, 1:2] ** 2)

            out_p0 = model(p_anchor)
            loss_p0 = torch.mean(out_p0[:, 2:3] ** 2)

            c_idx = torch.randint(0, n_col, (min(4096, n_col),), device=device)
            res = navier_stokes_2d_steady_residuals(
                lambda xx, yy: model(torch.cat([xx, yy], dim=1)),
                col_x_t[c_idx],
                col_y_t[c_idx],
                nu=nu,
            )
            loss_pde = torch.mean(res["r_cont"] ** 2 + res["r_mom_x"] ** 2 + res["r_mom_y"] ** 2)
            loss = 10.0 * (loss_stat + loss_top) + loss_p0 + loss_pde
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            if epoch % max(1, c_cfg["epochs"] // 12) == 0 or epoch == 1 or epoch == c_cfg["epochs"]:
                history.append(
                    {
                        "epoch": epoch,
                        "total_loss": float(loss.item()),
                        "bc_loss": float((loss_stat + loss_top).item()),
                        "pde_loss": float(loss_pde.item()),
                    }
                )

        duration = time.perf_counter() - t0
        model.eval()

        # Compare against Ghia et al. centerline profiles
        g_prof = ghia["profiles"][re_val]
        y_ref = np.array(g_prof["y"], dtype=np.float32)
        u_ref = np.array(g_prof["u"], dtype=np.float32)
        x_ref = np.array(g_prof["x"], dtype=np.float32)
        v_ref = np.array(g_prof["v"], dtype=np.float32)

        with torch.no_grad():
            inp_u = torch.tensor(np.column_stack([np.full_like(y_ref, 0.5), y_ref]), device=device)
            u_pred = model(inp_u)[:, 0].cpu().numpy()
            inp_v = torch.tensor(np.column_stack([x_ref, np.full_like(x_ref, 0.5)]), device=device)
            v_pred = model(inp_v)[:, 1].cpu().numpy()

        u_rmse = float(np.sqrt(np.mean((u_pred - u_ref) ** 2)))
        v_rmse = float(np.sqrt(np.mean((v_pred - v_ref) ** 2)))

        ckpt_path = artifacts / "models" / f"cavity_pinn_re{re_val}.pt"
        metrics_rec = {
            "reynolds": re_val,
            "u_centerline_rmse_vs_ghia": u_rmse,
            "v_centerline_rmse_vs_ghia": v_rmse,
            "train_seconds": round(duration, 3),
            "param_count": int(sum(p.numel() for p in model.parameters())),
        }
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "arch": "PINNMLP",
                "in_dim": 2,
                "out_dim": 3,
                "hidden_dim": c_cfg["hidden_dim"],
                "num_layers": c_cfg["num_layers"],
                "activation": "tanh",
                "lb": [0.0, 0.0],
                "ub": [1.0, 1.0],
                "reynolds": re_val,
                "nu": nu,
                "metrics": metrics_rec,
            },
            ckpt_path,
        )

        # Save 65x65 field snapshot for visualization
        g1d = np.linspace(0.0, 1.0, 65, dtype=np.float32)
        gx, gy = np.meshgrid(g1d, g1d)
        grid_xy = torch.tensor(np.column_stack([gx.ravel(), gy.ravel()]), device=device)
        with torch.no_grad():
            g_out = model(grid_xy).cpu().numpy()

        results[str(re_val)] = {
            **metrics_rec,
            "checkpoint": str(ckpt_path),
            "history": history,
            "y_ref": y_ref.tolist(),
            "u_ghia": u_ref.tolist(),
            "u_pred": u_pred.tolist(),
            "x_ref": x_ref.tolist(),
            "v_ghia": v_ref.tolist(),
            "v_pred": v_pred.tolist(),
            "grid_u": g_out[:, 0].reshape(65, 65),
            "grid_v": g_out[:, 1].reshape(65, 65),
        }

    # Plot validation figure
    plt.style.use("dark_background")
    fig, axes = plt.subplots(len(reynolds_list), 3, figsize=(14, 4.5 * len(reynolds_list)), dpi=150)
    if len(reynolds_list) == 1:
        axes = np.expand_dims(axes, axis=0)

    g1d = np.linspace(0.0, 1.0, 65)
    gx, gy = np.meshgrid(g1d, g1d)
    for row, re_val in enumerate(reynolds_list):
        r = results[str(re_val)]
        axes[row, 0].plot(r["u_ghia"], r["y_ref"], "o", color="#f59e0b", label="Ghia (1982) Benchmark")
        axes[row, 0].plot(r["u_pred"], r["y_ref"], "-", color="#38bdf8", linewidth=2, label="AeroTwin PINN")
        axes[row, 0].set_title(f"Re={re_val}: u(0.5, y) (RMSE={r['u_centerline_rmse_vs_ghia']:.4f})")
        axes[row, 0].set_xlabel("u")
        axes[row, 0].set_ylabel("y")
        axes[row, 0].legend(fontsize=8)
        axes[row, 0].grid(alpha=0.2)

        axes[row, 1].plot(r["x_ref"], r["v_ghia"], "o", color="#f59e0b", label="Ghia (1982) Benchmark")
        axes[row, 1].plot(r["x_ref"], r["v_pred"], "-", color="#22d3ee", linewidth=2, label="AeroTwin PINN")
        axes[row, 1].set_title(f"Re={re_val}: v(x, 0.5) (RMSE={r['v_centerline_rmse_vs_ghia']:.4f})")
        axes[row, 1].set_xlabel("x")
        axes[row, 1].set_ylabel("v")
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].grid(alpha=0.2)

        speed = np.sqrt(r["grid_u"] ** 2 + r["grid_v"] ** 2)
        im = axes[row, 2].contourf(gx, gy, speed, levels=25, cmap="viridis")
        axes[row, 2].streamplot(g1d, g1d, r["grid_u"], r["grid_v"], color="white", linewidth=0.7, density=1.2)
        axes[row, 2].set_title(f"Re={re_val}: Speed & Streamlines")
        fig.colorbar(im, ax=axes[row, 2])

    fig.tight_layout()
    plot_path = artifacts / "plots" / "cavity_validation.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    # Strip large grids before JSON serialization
    json_results = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("grid_")}
        for k, v in results.items()
    }
    payload = {
        "module": "lid_driven_cavity_2d",
        "benchmark_type": "Numerical finite-difference multigrid benchmark (Ghia et al., 1982; not experimental wind tunnel)",
        "seed": seed,
        "results": json_results,
        "plot_path": str(plot_path),
    }
    with (artifacts / "metrics" / "cavity_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    out = train_cavity_suite()
    print(json.dumps({k: {"u_rmse": v["u_centerline_rmse_vs_ghia"], "v_rmse": v["v_centerline_rmse_vs_ghia"]} for k, v in out["results"].items()}, indent=2))
