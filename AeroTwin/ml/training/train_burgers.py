"""Module A: 1D Viscous Burgers Equation Baseline MLP & Physics-Informed Neural Network."""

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

from ml.data.parsers import load_burgers_data
from ml.models.networks import PINNMLP
from ml.physics.equations import burgers_pde_residual
from ml.utils.config import get_device, load_config, set_seed


def _metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    rmse = float(np.sqrt(mse))
    denom = float(np.linalg.norm(target))
    rel_l2 = float(np.linalg.norm(diff) / max(denom, 1e-12))
    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"mae": mae, "mse": mse, "rmse": rmse, "rel_l2": rel_l2, "r2": r2}


def train_burgers_suite(
    mode: str = "standard",
    seed: int = 42,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    tag_prefix: str = "",
) -> dict[str, Any]:
    """Train both Supervised Baseline MLP and Burgers PINN, evaluate, and save plots/checkpoints."""
    set_seed(seed)
    cfg = load_config()
    t_cfg = cfg["training"]["burgers"][mode]
    device = get_device()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "models").mkdir(parents=True, exist_ok=True)
    (artifacts / "metrics").mkdir(parents=True, exist_ok=True)
    (artifacts / "plots").mkdir(parents=True, exist_ok=True)

    data = load_burgers_data()
    x_grid = data["x"]      # (256,)
    t_grid = data["t"]      # (100,)
    usol = data["usol"]     # (256, 100)
    nu = data["nu"]

    X, T = np.meshgrid(x_grid, t_grid, indexing="ij")  # (256, 100)
    xt_all = np.column_stack([X.ravel(), T.ravel()]).astype(np.float32)
    u_all = usol.ravel()[:, None].astype(np.float32)

    # Initial condition t=0: u(x, 0) = -sin(pi * x)
    x_ic = x_grid[:, None].astype(np.float32)
    t_ic = np.zeros_like(x_ic)
    u_ic = usol[:, 0:1].astype(np.float32)

    # Boundary conditions x=-1 and x=+1: u(+-1, t) = 0
    t_bc = t_grid[:, None].astype(np.float32)
    x_bc_lo = np.full_like(t_bc, -1.0)
    x_bc_hi = np.full_like(t_bc, 1.0)
    xt_bc = np.vstack([np.hstack([x_bc_lo, t_bc]), np.hstack([x_bc_hi, t_bc])]).astype(np.float32)
    u_bc = np.zeros((len(xt_bc), 1), dtype=np.float32)

    rng = np.random.default_rng(seed)
    ic_idx = rng.choice(len(x_ic), size=min(t_cfg["n_ic"], len(x_ic)), replace=False)
    bc_idx = rng.choice(len(xt_bc), size=min(t_cfg["n_bc"], len(xt_bc)), replace=False)
    data_idx = rng.choice(len(xt_all), size=min(t_cfg["n_data"], len(xt_all)), replace=False)

    xt_sup = np.vstack(
        [
            np.hstack([x_ic[ic_idx], t_ic[ic_idx]]),
            xt_bc[bc_idx],
            xt_all[data_idx],
        ]
    ).astype(np.float32)
    u_sup = np.vstack([u_ic[ic_idx], u_bc[bc_idx], u_all[data_idx]]).astype(np.float32)

    xt_sup_t = torch.tensor(xt_sup, device=device)
    u_sup_t = torch.tensor(u_sup, device=device)
    xt_all_t = torch.tensor(xt_all, device=device)

    lb = [-1.0, 0.0]
    ub = [1.0, float(t_grid.max())]

    def _train_model(is_pinn: bool, tag: str) -> dict[str, Any]:
        model = PINNMLP(
            in_dim=2,
            out_dim=1,
            hidden_dim=t_cfg["hidden_dim"],
            num_layers=t_cfg["num_layers"],
            activation="tanh",
            lb=lb,
            ub=ub,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=t_cfg["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_cfg["epochs"], eta_min=1e-5)

        # Latin-hypercube-like stratified collocation points in [-1, 1] x [0, 0.99]
        n_col = t_cfg["n_collocation"]
        col_x = rng.uniform(-1.0, 1.0, size=(n_col, 1)).astype(np.float32)
        col_t = rng.uniform(0.0, float(t_grid.max()), size=(n_col, 1)).astype(np.float32)
        col_x_t = torch.tensor(col_x, device=device)
        col_t_t = torch.tensor(col_t, device=device)

        history: list[dict[str, float]] = []
        t0 = time.perf_counter()

        for epoch in range(1, t_cfg["epochs"] + 1):
            opt.zero_grad()
            u_pred_sup = model(xt_sup_t)
            loss_data = torch.mean((u_pred_sup - u_sup_t) ** 2)

            if is_pinn:
                pde = burgers_pde_residual(
                    lambda xx, tt: model(torch.cat([xx, tt], dim=1)),
                    col_x_t,
                    col_t_t,
                    nu=nu,
                )
                loss_pde = torch.mean(pde["residual"] ** 2)
                loss = loss_data + 0.5 * loss_pde
            else:
                loss_pde = torch.tensor(0.0, device=device)
                loss = loss_data

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            scheduler.step()

            if epoch % max(1, t_cfg["epochs"] // 20) == 0 or epoch == 1 or epoch == t_cfg["epochs"]:
                rec = {
                    "epoch": epoch,
                    "total_loss": float(loss.item()),
                    "data_loss": float(loss_data.item()),
                    "pde_loss": float(loss_pde.item()),
                }
                history.append(rec)
                if progress_cb:
                    progress_cb({"model": tag, **rec})

        # Optional L-BFGS refinement for PINN
        if is_pinn and t_cfg.get("lbfgs_steps", 0) > 0:
            lbfgs = torch.optim.LBFGS(
                model.parameters(),
                max_iter=t_cfg["lbfgs_steps"],
                tolerance_grad=1e-7,
                tolerance_change=1e-9,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                lbfgs.zero_grad()
                ld = torch.mean((model(xt_sup_t) - u_sup_t) ** 2)
                pde = burgers_pde_residual(
                    lambda xx, tt: model(torch.cat([xx, tt], dim=1)),
                    col_x_t,
                    col_t_t,
                    nu=nu,
                )
                lp = torch.mean(pde["residual"] ** 2)
                tot = ld + 0.5 * lp
                tot.backward()
                return tot

            lbfgs.step(_closure)

        duration = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            t_inf0 = time.perf_counter()
            u_pred_all = model(xt_all_t).cpu().numpy().reshape(usol.shape)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        # Evaluate PDE residual over full grid
        pde_eval = burgers_pde_residual(
            lambda xx, tt: model(torch.cat([xx, tt], dim=1)),
            xt_all_t[:, 0:1],
            xt_all_t[:, 1:2],
            nu=nu,
        )
        res_grid = pde_eval["residual"].detach().cpu().numpy().reshape(usol.shape)
        res_mse = float(np.mean(res_grid**2))
        res_max = float(np.max(np.abs(res_grid)))

        # Boundary condition error on exact boundary
        xt_bc_t = torch.tensor(xt_bc, device=device)
        with torch.no_grad():
            bc_err = float(torch.sqrt(torch.mean(model(xt_bc_t) ** 2)).item())

        m = _metrics(u_pred_all, usol)
        m["pde_residual_mse"] = res_mse
        m["pde_residual_max"] = res_max
        m["bc_rmse"] = bc_err
        m["train_seconds"] = round(duration, 3)
        m["inference_ms"] = round(inf_ms, 3)
        m["param_count"] = int(sum(p.numel() for p in model.parameters()))

        ckpt_path = artifacts / "models" / f"{tag}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "arch": "PINNMLP",
                "in_dim": 2,
                "out_dim": 1,
                "hidden_dim": t_cfg["hidden_dim"],
                "num_layers": t_cfg["num_layers"],
                "activation": "tanh",
                "lb": lb,
                "ub": ub,
                "nu": nu,
                "mode": mode,
                "seed": seed,
                "metrics": m,
            },
            ckpt_path,
        )
        return {"metrics": m, "history": history, "pred": u_pred_all, "residual": res_grid, "checkpoint": str(ckpt_path)}

    res_base = _train_model(is_pinn=False, tag=f"{tag_prefix}burgers_baseline")
    res_pinn = _train_model(is_pinn=True, tag=f"{tag_prefix}burgers_pinn")

    # Save diagnostic heatmap comparison
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=150)
    extent = [float(t_grid.min()), float(t_grid.max()), float(x_grid.min()), float(x_grid.max())]

    im0 = axes[0, 0].imshow(usol, aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 0].set_title("Exact Reference u(x, t)")
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(res_base["pred"], aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 1].set_title(f"Baseline MLP (Rel L2={res_base['metrics']['rel_l2']:.4f})")
    fig.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].imshow(res_pinn["pred"], aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 2].set_title(f"Burgers PINN (Rel L2={res_pinn['metrics']['rel_l2']:.4f})")
    fig.colorbar(im2, ax=axes[0, 2])

    err_base = np.abs(res_base["pred"] - usol)
    err_pinn = np.abs(res_pinn["pred"] - usol)
    vmax_err = max(float(np.percentile(err_base, 99)), float(np.percentile(err_pinn, 99)), 1e-4)

    im3 = axes[1, 0].imshow(err_base, aspect="auto", origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=vmax_err)
    axes[1, 0].set_title("Baseline |Error|")
    fig.colorbar(im3, ax=axes[1, 0])

    im4 = axes[1, 1].imshow(err_pinn, aspect="auto", origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=vmax_err)
    axes[1, 1].set_title("PINN |Error|")
    fig.colorbar(im4, ax=axes[1, 1])

    im5 = axes[1, 2].imshow(np.abs(res_pinn["residual"]), aspect="auto", origin="lower", extent=extent, cmap="magma")
    axes[1, 2].set_title("PINN |PDE Residual|")
    fig.colorbar(im5, ax=axes[1, 2])

    for ax in axes.ravel():
        ax.set_xlabel("t")
        ax.set_ylabel("x")
    fig.tight_layout()
    plot_path = artifacts / "plots" / f"{tag_prefix}burgers_comparison.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "module": "burgers_1d",
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "n_supervised": int(len(xt_sup)),
        "n_collocation": int(t_cfg["n_collocation"]),
        "baseline": {**res_base["metrics"], "checkpoint": res_base["checkpoint"], "history": res_base["history"]},
        "pinn": {**res_pinn["metrics"], "checkpoint": res_pinn["checkpoint"], "history": res_pinn["history"]},
        "plot_path": str(plot_path),
    }
    with (artifacts / "metrics" / f"{tag_prefix}burgers_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else "standard"
    out = train_burgers_suite(mode=m)
    print(json.dumps({"baseline": out["baseline"], "pinn": out["pinn"]}, indent=2))
