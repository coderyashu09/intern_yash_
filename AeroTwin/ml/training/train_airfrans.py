"""Module C: AirfRANS Aerodynamic Surrogate (Supervised MLP Baseline & RANS-Informed PINN)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ml.models.networks import AirfRANSSurrogateNet
from ml.physics.equations import steady_rans_2d_residuals
from ml.preprocessing.airfrans_prep import (
    compute_surface_force_coefficients,
    load_single_airfrans_case,
)
from ml.utils.config import get_device, load_config, set_seed


class AirfransHDF5Dataset(Dataset):
    """Memory-efficient indexed HDF5 dataset (loads chunks into RAM or reads lazily)."""

    def __init__(self, h5_path: Path, group: str, x_mean: np.ndarray, x_std: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> None:
        self.h5_path = h5_path
        self.group = group
        with h5py.File(h5_path, "r") as f:
            grp = f[group]
            self.X = np.asarray(grp["X"], dtype=np.float32)
            self.Y = np.asarray(grp["Y"], dtype=np.float32)
            self.is_surface = np.asarray(grp["is_surface"], dtype=np.uint8)
        self.X_norm = (self.X - x_mean) / x_std
        self.Y_norm = (self.Y - y_mean) / y_std

    def __len__(self) -> int:
        return len(self.X_norm)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X_norm[idx]),
            torch.from_numpy(self.Y_norm[idx]),
            torch.tensor(self.is_surface[idx], dtype=torch.uint8),
        )


def _compute_field_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    diff = pred - true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    denom = float(np.linalg.norm(true))
    rel_l2 = float(np.linalg.norm(diff) / max(denom, 1e-12))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - np.sum(diff**2) / max(ss_tot, 1e-12))
    return {"mae": mae, "rmse": rmse, "rel_l2": rel_l2, "r2": r2}


def train_airfrans_model(
    arch: str = "rans_resnet",
    use_physics: bool = True,
    h5_path: Path | None = None,
    epochs: int = 35,
    batch_size: int = 8192,
    hidden_dim: int = 256,
    num_layers: int = 6,
    lr: float = 1e-3,
    physics_weight: float = 0.05,
    bc_weight: float = 0.5,
    seed: int = 42,
    resume_checkpoint: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Train either supervised MLP baseline or RANS-informed surrogate on AirfRANS HDF5."""
    set_seed(seed)
    cfg = load_config()
    device = get_device()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "models").mkdir(parents=True, exist_ok=True)
    (artifacts / "checkpoints").mkdir(parents=True, exist_ok=True)
    (artifacts / "metrics").mkdir(parents=True, exist_ok=True)

    if h5_path is None:
        h5_path = Path(cfg["paths"]["processed_dir"]) / "airfrans_scarce.h5"
    model_tag = tag or ("airfrans_rans_pinn" if use_physics else "airfrans_mlp_baseline")

    with h5py.File(h5_path, "r") as f:
        x_mean = np.asarray(f["scaler/x_mean"], dtype=np.float32)
        x_std = np.asarray(f["scaler/x_std"], dtype=np.float32)
        y_mean = np.asarray(f["scaler/y_mean"], dtype=np.float32)
        y_std = np.asarray(f["scaler/y_std"], dtype=np.float32)
        split_name = str(f.attrs.get("split_name", "scarce"))
        test_cases = json.loads(f["test"].attrs["case_ids"])

    train_ds = AirfransHDF5Dataset(h5_path, "train", x_mean, x_std, y_mean, y_std)
    val_ds = AirfransHDF5Dataset(h5_path, "val", x_mean, x_std, y_mean, y_std)
    test_ds = AirfransHDF5Dataset(h5_path, "test", x_mean, x_std, y_mean, y_std)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = AirfRANSSurrogateNet(
        in_dim=8,
        out_dim=4,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        arch="mlp_baseline" if arch == "mlp_baseline" else "rans_resnet",
        activation="silu",
        num_fourier_features=32 if arch != "mlp_baseline" else 0,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    start_epoch = 1
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume_checkpoint and resume_checkpoint.is_file():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    x_mean_t = torch.tensor(x_mean, device=device)
    x_std_t = torch.tensor(x_std, device=device)
    y_mean_t = torch.tensor(y_mean, device=device)
    y_std_t = torch.tensor(y_std, device=device)
    nu_mol = float(cfg["physics"]["air_nu_kinematic"])

    # Characteristic scales for conditioning steady RANS residuals
    u_char = float(max(abs(y_std[0]), abs(y_std[1]), 50.0))
    p_char = u_char**2

    best_path = artifacts / "models" / f"{model_tag}.pt"
    last_path = artifacts / "checkpoints" / f"{model_tag}_last.pt"
    patience = 12
    no_improve = 0
    cancelled = False
    t_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        if cancel_check and cancel_check():
            cancelled = True
            break
        model.train()
        tr_data_loss = 0.0
        tr_phys_loss = 0.0
        tr_bc_loss = 0.0
        n_batches = 0

        for xb, yb, is_surf in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            is_surf = is_surf.to(device)

            opt.zero_grad()
            y_hat = model(xb)
            loss_data = torch.mean((y_hat - yb) ** 2)

            # No-slip boundary condition enforcement on airfoil surface points (u=0, v=0, nut=0)
            surf_mask = is_surf == 1
            if surf_mask.any():
                y_surf_phys = y_hat[surf_mask] * y_std_t + y_mean_t
                # Enforce u=0, v=0, nut=0 normalized by velocity/nut std
                loss_bc = (
                    torch.mean((y_surf_phys[:, 0:2] / y_std_t[0:2]) ** 2)
                    + torch.mean((y_surf_phys[:, 3:4] / y_std_t[3:4]) ** 2)
                )
            else:
                loss_bc = torch.tensor(0.0, device=device)

            if use_physics:
                # Sample up to 1024 interior points per batch for exact float32 RANS autograd residuals
                int_idx = torch.nonzero(is_surf == 0, as_tuple=False).squeeze(-1)
                if len(int_idx) > 0:
                    sub = int_idx[torch.randperm(len(int_idx), device=device)[: min(1024, len(int_idx))]]
                    rans = steady_rans_2d_residuals(
                        model,
                        xb[sub],
                        x_mean_t,
                        x_std_t,
                        y_mean_t,
                        y_std_t,
                        nu_molecular=nu_mol,
                    )
                    r_c = rans["r_cont"] / u_char
                    r_mx = rans["r_mom_x"] / p_char
                    r_my = rans["r_mom_y"] / p_char
                    # Huber-like clamping avoids rare near-wall spike destabilizing Adam
                    loss_phys = torch.mean(torch.clamp(r_c**2, max=10.0) + torch.clamp(r_mx**2 + r_my**2, max=10.0))
                else:
                    loss_phys = torch.tensor(0.0, device=device)
                loss = loss_data + bc_weight * loss_bc + physics_weight * loss_phys
            else:
                loss_phys = torch.tensor(0.0, device=device)
                loss = loss_data

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tr_data_loss += float(loss_data.item())
            tr_phys_loss += float(loss_phys.item())
            tr_bc_loss += float(loss_bc.item())
            n_batches += 1

        sched.step()

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                val_loss_sum += float(torch.mean((model(xb) - yb) ** 2).item())
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)

        rec = {
            "epoch": epoch,
            "train_data_loss": round(tr_data_loss / max(n_batches, 1), 6),
            "train_bc_loss": round(tr_bc_loss / max(n_batches, 1), 6),
            "train_phys_loss": round(tr_phys_loss / max(n_batches, 1), 6),
            "val_loss": round(val_loss, 6),
            "lr": float(opt.param_groups[0]["lr"]),
            "gpu_mem_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        }
        history.append(rec)
        if progress_cb:
            progress_cb({"model": model_tag, **rec})

        ckpt_bundle = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "arch": "mlp_baseline" if arch == "mlp_baseline" else "rans_resnet",
            "use_physics": use_physics,
            "in_dim": 8,
            "out_dim": 4,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "activation": "silu",
            "num_fourier_features": 32 if arch != "mlp_baseline" else 0,
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "y_mean": y_mean.tolist(),
            "y_std": y_std.tolist(),
            "split_name": split_name,
            "seed": seed,
        }
        torch.save(ckpt_bundle, last_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            ckpt_bundle["best_val_loss"] = best_val_loss
            torch.save(ckpt_bundle, best_path)
        else:
            no_improve += 1
            if no_improve >= patience and epoch >= 15:
                break

    train_duration = time.perf_counter() - t_start

    # Load best checkpoint for held-out test evaluation
    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    # 1. Held-out test point-cloud metrics
    test_loader = DataLoader(test_ds, batch_size=16384, shuffle=False)
    preds_phys = []
    trues_phys = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb, _ in test_loader:
            pred_hat = model(xb.to(device)).cpu().numpy()
            preds_phys.append(pred_hat * y_std + y_mean)
            trues_phys.append(yb.numpy() * y_std + y_mean)
    inf_total_ms = (time.perf_counter() - t_inf0) * 1000.0
    pred_all = np.vstack(preds_phys)
    true_all = np.vstack(trues_phys)

    field_names = ["ux", "uy", "p", "nut"]
    field_metrics = {name: _compute_field_metrics(pred_all[:, i], true_all[:, i]) for i, name in enumerate(field_names)}

    # 2. Physics residual check on 4,096 held-out test interior points
    test_int_mask = test_ds.is_surface == 0
    test_int_x = test_ds.X_norm[test_int_mask][:4096]
    test_int_t = torch.tensor(test_int_x, device=device)
    rans_eval = steady_rans_2d_residuals(
        model, test_int_t, x_mean_t, x_std_t, y_mean_t, y_std_t, nu_molecular=nu_mol
    )
    cont_rms = float(torch.sqrt(torch.mean(rans_eval["r_cont"] ** 2)).item())
    mom_rms = float(torch.sqrt(torch.mean(rans_eval["r_mom_x"] ** 2 + rans_eval["r_mom_y"] ** 2)).item())

    # 3. Evaluate aerodynamic surface Cp, Cl, Cd_p on 15 held-out test simulations directly from VTP
    airfrans_dir = Path(cfg["paths"]["airfrans_dir"])
    eval_cases = test_cases[:15]
    cl_errs = []
    cdp_errs = []
    cp_rmses = []
    case_eval_rows = []
    for cid in eval_cases:
        rec = load_single_airfrans_case(cid, airfrans_dir, n_internal_sample=1024, n_surface_sample=None)
        x_s_norm = (rec["x_surf"] - x_mean) / x_std
        with torch.no_grad():
            p_pred_surf = (
                model(torch.tensor(x_s_norm, device=device)).cpu().numpy() * y_std + y_mean
            )[:, 2]
        cl_pred, cdp_pred = compute_surface_force_coefficients(
            rec["aerofoil_pts"].astype(np.float64),
            rec["aerofoil_lines"],
            rec["aerofoil_normals_out"].astype(np.float64),
            p_pred_surf.astype(np.float64),
            rec["meta"].u_inf,
            rec["meta"].alpha_deg,
        )
        q = 0.5 * (rec["meta"].u_inf**2)
        cp_true = rec["aerofoil_p"] / q
        cp_pred = p_pred_surf / q
        cp_rmse = float(np.sqrt(np.mean((cp_pred - cp_true) ** 2)))
        cl_err = abs(cl_pred - rec["cl_ref"])
        cdp_err = abs(cdp_pred - rec["cd_p_ref"])
        cl_errs.append(cl_err)
        cdp_errs.append(cdp_err)
        cp_rmses.append(cp_rmse)
        case_eval_rows.append(
            {
                "case_id": cid,
                "alpha_deg": rec["meta"].alpha_deg,
                "reynolds": rec["meta"].reynolds,
                "cl_ref": round(rec["cl_ref"], 5),
                "cl_pred": round(cl_pred, 5),
                "cd_p_ref": round(rec["cd_p_ref"], 5),
                "cd_p_pred": round(cdp_pred, 5),
                "cp_rmse": round(cp_rmse, 5),
            }
        )

    metrics = {
        "model_tag": model_tag,
        "arch": "mlp_baseline" if arch == "mlp_baseline" else "rans_resnet",
        "use_physics": use_physics,
        "split_name": split_name,
        "epochs_completed": len(history),
        "cancelled": cancelled,
        "best_val_loss": round(best_val_loss, 6),
        "field_metrics": field_metrics,
        "physics_residuals": {
            "continuity_rms_s_inv": cont_rms,
            "momentum_rms_m_s2": mom_rms,
            "normalized_continuity_rms": cont_rms / u_char,
            "normalized_momentum_rms": mom_rms / p_char,
        },
        "aerodynamic_surface_metrics": {
            "n_eval_cases": len(eval_cases),
            "cl_mae": float(np.mean(cl_errs)),
            "cd_p_mae": float(np.mean(cdp_errs)),
            "cp_rmse_mean": float(np.mean(cp_rmses)),
            "cases": case_eval_rows,
        },
        "train_seconds": round(train_duration, 2),
        "test_inference_ms_total": round(inf_total_ms, 2),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "checkpoint": str(best_path),
    }

    # Save metrics back into checkpoint too
    best_ckpt["metrics"] = metrics
    torch.save(best_ckpt, best_path)

    with (artifacts / "metrics" / f"{model_tag}_metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "history": history}, f, indent=2)

    return {"metrics": metrics, "history": history}


def train_airfrans_comparison_suite(epochs: int = 35, seed: int = 42) -> dict[str, Any]:
    """Train both AirfRANS MLP baseline and RANS-informed ResNet surrogate and generate comparison plots."""
    cfg = load_config()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "plots").mkdir(parents=True, exist_ok=True)

    base = train_airfrans_model(
        arch="mlp_baseline",
        use_physics=False,
        epochs=epochs,
        hidden_dim=192,
        num_layers=5,
        seed=seed,
        tag="airfrans_mlp_baseline",
    )
    rans = train_airfrans_model(
        arch="rans_resnet",
        use_physics=True,
        epochs=epochs,
        hidden_dim=256,
        num_layers=6,
        seed=seed,
        tag="airfrans_rans_pinn",
    )

    # Generate training loss & field comparison plot
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    b_ep = [h["epoch"] for h in base["history"]]
    b_vl = [h["val_loss"] for h in base["history"]]
    r_ep = [h["epoch"] for h in rans["history"]]
    r_vl = [h["val_loss"] for h in rans["history"]]
    axes[0].plot(b_ep, b_vl, label="MLP Baseline Val Loss", color="#f59e0b", linewidth=2)
    axes[0].plot(r_ep, r_vl, label="RANS-Informed ResNet Val Loss", color="#38bdf8", linewidth=2)
    axes[0].set_title("AirfRANS Validation Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized MSE")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    fields = ["ux", "uy", "p", "nut"]
    b_l2 = [base["metrics"]["field_metrics"][f]["rel_l2"] for f in fields]
    r_l2 = [rans["metrics"]["field_metrics"][f]["rel_l2"] for f in fields]
    x_pos = np.arange(len(fields))
    axes[1].bar(x_pos - 0.18, b_l2, width=0.35, label="MLP Baseline", color="#f59e0b")
    axes[1].bar(x_pos + 0.18, r_l2, width=0.35, label="RANS-Informed ResNet", color="#38bdf8")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(fields)
    axes[1].set_title("Held-Out Test Relative L2 Error by Field")
    axes[1].set_ylabel("Relative L2 Error")
    axes[1].legend()
    axes[1].grid(alpha=0.2, axis="y")

    fig.tight_layout()
    plot_path = artifacts / "plots" / "airfrans_model_comparison.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    comparison = {
        "baseline": base["metrics"],
        "rans_pinn": rans["metrics"],
        "plot_path": str(plot_path),
    }
    with (artifacts / "metrics" / "airfrans_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    return comparison


if __name__ == "__main__":
    import sys
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    out = train_airfrans_comparison_suite(epochs=ep)
    print(json.dumps({
        "baseline_fields": out["baseline"]["field_metrics"],
        "rans_fields": out["rans_pinn"]["field_metrics"],
        "rans_cl_mae": out["rans_pinn"]["aerodynamic_surface_metrics"]["cl_mae"],
    }, indent=2))
