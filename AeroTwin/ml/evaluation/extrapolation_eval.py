"""Evaluate trained AirfRANS models separately on interpolation vs Re/AoA extrapolation splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.inference.predictor import _load_airfrans_checkpoint
from ml.preprocessing.airfrans_prep import load_single_airfrans_case
from ml.utils.config import get_device, load_config


def _rel_l2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true) / max(float(np.linalg.norm(true)), 1e-12))


def evaluate_interpolation_vs_extrapolation(n_cases_per_split: int = 12) -> dict[str, Any]:
    """Compare AirfRANS models on official test (interp), Reynolds extrap, and AoA extrap."""
    cfg = load_config()
    device = get_device()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    airfrans_dir = Path(cfg["paths"]["airfrans_dir"])
    splits_path = Path(cfg["paths"]["splits_dir"]) / "airfrans_splits.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    # Select held-out cases truly outside the scarce training envelope for Re & AoA extrap
    re_test_cases = [
        c for c in splits["reynolds"]["test"]
        if (float(c.split("_")[2]) < 46.8 or float(c.split("_")[2]) > 78.0)
    ][:n_cases_per_split]
    aoa_test_cases = [
        c for c in splits["aoa"]["test"]
        if (float(c.split("_")[3]) < -2.5 or float(c.split("_")[3]) > 12.5)
    ][:n_cases_per_split]
    interp_cases = splits["scarce"]["test"][:n_cases_per_split]

    eval_groups = {
        "interpolation_test": interp_cases,
        "reynolds_extrapolation": re_test_cases,
        "aoa_extrapolation": aoa_test_cases,
    }

    models_out: dict[str, Any] = {}
    rng = np.random.default_rng(123)

    for model_name in ["airfrans_mlp_baseline", "airfrans_rans_pinn"]:
        ckpt_path = artifacts / "models" / f"{model_name}.pt"
        model, ckpt = _load_airfrans_checkpoint(ckpt_path, device)
        x_mean = np.array(ckpt["x_mean"], dtype=np.float32)
        x_std = np.array(ckpt["x_std"], dtype=np.float32)
        y_mean = np.array(ckpt["y_mean"], dtype=np.float32)
        y_std = np.array(ckpt["y_std"], dtype=np.float32)

        group_metrics: dict[str, Any] = {}
        for grp_name, case_ids in eval_groups.items():
            preds_list = []
            trues_list = []
            for cid in case_ids:
                rec = load_single_airfrans_case(
                    cid, airfrans_dir, n_internal_sample=1024, n_surface_sample=128, rng=rng
                )
                x_all = np.vstack([rec["x_int"], rec["x_surf"]])
                y_all = np.vstack([rec["y_int"], rec["y_surf"]])
                x_norm = (x_all - x_mean) / x_std
                with torch.no_grad():
                    y_pred = model(torch.tensor(x_norm, device=device)).cpu().numpy() * y_std + y_mean
                preds_list.append(y_pred)
                trues_list.append(y_all)

            p_arr = np.vstack(preds_list)
            t_arr = np.vstack(trues_list)
            group_metrics[grp_name] = {
                "n_cases": len(case_ids),
                "ux_rel_l2": round(_rel_l2(p_arr[:, 0], t_arr[:, 0]), 4),
                "uy_rel_l2": round(_rel_l2(p_arr[:, 1], t_arr[:, 1]), 4),
                "p_rel_l2": round(_rel_l2(p_arr[:, 2], t_arr[:, 2]), 4),
                "nut_rel_l2": round(_rel_l2(p_arr[:, 3], t_arr[:, 3]), 4),
            }
        models_out[model_name] = group_metrics

    out_path = artifacts / "metrics" / "extrapolation_metrics.json"
    out_path.write_text(json.dumps(models_out, indent=2), encoding="utf-8")
    return models_out


if __name__ == "__main__":
    print(json.dumps(evaluate_interpolation_vs_extrapolation(), indent=2))
