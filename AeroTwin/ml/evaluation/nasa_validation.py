"""Module E: NASA NACA 0012 Experimental & CFL3D SA Validation Suite.

Compares trained AirfRANS models against NASA TMR NACA 0012 data ONLY under compatible
operating conditions (Re = 6.0e6, Mach <= 0.15 incompressible regime, NACA 0012 geometry),
explicitly reporting mismatches (sharp vs blunt TE, tripped vs free transition, pressure-only Cd_p).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.data.parsers import load_all_nasa_validation
from ml.inference.predictor import run_airfoil_prediction
from ml.utils.config import load_config


def run_nasa_naca0012_validation(model_name: str = "airfrans_rans_pinn") -> dict[str, Any]:
    """Compare trained surrogate predictions on NACA 0012 against NASA Ladson & CFL3D SA data."""
    cfg = load_config()
    artifacts = Path(cfg["paths"]["artifacts_dir"])
    (artifacts / "metrics").mkdir(parents=True, exist_ok=True)
    (artifacts / "plots").mkdir(parents=True, exist_ok=True)

    nasa = load_all_nasa_validation()

    # 1. Extract NASA CFL3D SA reference Cl & Cd (Re = 6M, Mach = 0.15, alpha = 0, 10, 15)
    cfl_clcd = nasa["n0012clcd_cfl3d_sa.dat"]["zones"][0]["data"]  # (3, 3): alpha, cl, cd
    # Extract Ladson 120-grit experimental data (Re = 6M, Mach = 0.15, tripped)
    ladson_zones = {z["name"]: z["data"] for z in nasa["CLCD_Ladson_expdata.dat"]["zones"]}
    ladson_120 = ladson_zones["120 grit"]
    # Extract McCroskey linear lift slope
    mccroskey = nasa["0012.mccroskeydata.cl.dat"]["zones"][0]["data"]
    # Extract CFL3D SA Cp at alpha=0, 10, 15
    cfl_cp_zones = {z["name"]: z["data"] for z in nasa["n0012cp_cfl3d_sa.dat"]["zones"]}
    # Extract Ladson experimental Cp (note: Mach=0.30, AR=1.333 -> labeled qualitative/condition-mismatch)
    ladson_cp_zones = {z["name"]: z["data"] for z in nasa["CP_Ladson.dat"]["zones"]}
    # Extract Gregory experimental Cp (Re=2.88M, upper surface only, digitized)
    gregory_cp_zones = {z["name"]: z["data"] for z in nasa["CP_Gregory_expdata.dat"]["zones"]}

    # 2. Run real AeroTwin predictions on UIUC NACA 0012 at Re=6.0e6 across alpha in [-4, 0, 4, 8, 10, 12, 15]
    alphas_sweep = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    pred_cl = []
    pred_cdp = []
    cp_curves: dict[str, Any] = {}

    for a in alphas_sweep:
        res = run_airfoil_prediction(
            airfoil_id="n0012",
            alpha_deg=a,
            reynolds=6.0e6,
            model_name=model_name,
            nx=80,
            ny=50,
        )
        pred_cl.append(res["aerodynamics"]["cl_pressure_integrated"])
        pred_cdp.append(res["aerodynamics"]["cd_pressure_only"])
        if a in (0.0, 10.0, 15.0):
            cp_curves[str(int(a))] = {
                "x": res["surface"]["x"],
                "y": res["surface"]["y"],
                "cp_pred": res["surface"]["cp"],
            }

    # Quantitative Cl comparison against NASA CFL3D SA at matched alpha = [0, 10, 15] and Ladson 120-grit interpolation
    matched_idx = [alphas_sweep.index(0.0), alphas_sweep.index(10.0), alphas_sweep.index(15.0)]
    pred_cl_0_10_15 = np.array([pred_cl[i] for i in matched_idx])
    cfl_cl_0_10_15 = cfl_clcd[:, 1]
    cl_mae_vs_cfl3d = float(np.mean(np.abs(pred_cl_0_10_15 - cfl_cl_0_10_15)))

    # Interpolate Ladson 120 grit Cl inside AirfRANS [-4, 15] range
    lad_mask = (ladson_120[:, 0] >= -4.0) & (ladson_120[:, 0] <= 15.0)
    lad_alphas = ladson_120[lad_mask, 0]
    lad_cls = ladson_120[lad_mask, 1]
    pred_at_lad = np.interp(lad_alphas, alphas_sweep, pred_cl)
    cl_mae_vs_ladson = float(np.mean(np.abs(pred_at_lad - lad_cls)))

    # Generate NASA Validation Figure
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)

    # Panel 1: Cl vs Alpha
    axes[0].plot(ladson_120[:, 0], ladson_120[:, 1], "o", color="#f59e0b", markersize=4, label="Ladson Exp (Re=6M, 120 grit)")
    axes[0].plot(cfl_clcd[:, 0], cfl_clcd[:, 1], "s", color="#10b981", markersize=7, label="NASA CFL3D SA (Re=6M, M=0.15)")
    axes[0].plot(mccroskey[:, 0], mccroskey[:, 1], "--", color="#94a3b8", linewidth=1.2, label="McCroskey Linear Fit")
    axes[0].plot(alphas_sweep, pred_cl, "-o", color="#38bdf8", linewidth=2, markersize=4, label=f"AeroTwin ({model_name})")
    axes[0].set_title(f"NACA 0012 Cl vs Alpha (MAE vs CFL3D={cl_mae_vs_cfl3d:.3f})")
    axes[0].set_xlabel("Angle of Attack (deg)")
    axes[0].set_ylabel("Lift Coefficient (Cl)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.2)

    # Panel 2: Cp at alpha=10 deg (NASA CFL3D SA vs AeroTwin)
    cfl_cp10 = cfl_cp_zones["alpha=10"]
    axes[1].plot(cfl_cp10[:, 0], cfl_cp10[:, 1], "-", color="#10b981", linewidth=2, label="NASA CFL3D SA (alpha=10)")
    axes[1].plot(cp_curves["10"]["x"], cp_curves["10"]["cp_pred"], "--", color="#38bdf8", linewidth=1.8, label="AeroTwin Surrogate (alpha=10)")
    axes[1].invert_yaxis()
    axes[1].set_title("Surface Cp at alpha = 10 deg, Re = 6M")
    axes[1].set_xlabel("x / c")
    axes[1].set_ylabel("Cp (inverted)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)

    # Panel 3: Cd_p (predicted pressure drag) vs Total Cd (NASA reference) — clearly labeled!
    axes[2].plot(ladson_120[:, 0], ladson_120[:, 2], "o", color="#f59e0b", markersize=4, label="Ladson Total Cd (Viscous + Pressure)")
    axes[2].plot(cfl_clcd[:, 0], cfl_clcd[:, 2], "s", color="#10b981", markersize=7, label="NASA CFL3D Total Cd")
    axes[2].plot(alphas_sweep, pred_cdp, "-o", color="#38bdf8", linewidth=2, markersize=4, label="AeroTwin Pressure Drag Cd_p only")
    axes[2].set_title("Drag Comparison (Note: Pressure-Only Cd_p vs Total Cd)")
    axes[2].set_xlabel("Angle of Attack (deg)")
    axes[2].set_ylabel("Drag Coefficient")
    axes[2].set_ylim(0, 0.06)
    axes[2].legend(fontsize=7.5)
    axes[2].grid(alpha=0.2)

    fig.tight_layout()
    plot_path = artifacts / "plots" / "nasa_naca0012_validation.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    report = {
        "model_name": model_name,
        "conditions_matched": {
            "geometry": "NACA 0012 (UIUC n0012.dat vs NASA TMR sharp-TE 0012)",
            "reynolds": 6.0e6,
            "airfrans_regime": "Incompressible RANS SST (M ~ 0.1-0.25 equivalent), Re 2M-6M",
            "nasa_cfl3d_regime": "Mach 0.15, Re 6M, fully turbulent SA",
            "ladson_exp_regime": "Mach 0.15, Re 6M, tripped 120 grit",
        },
        "condition_mismatches_and_limitations": [
            "AirfRANS uses k-omega SST RANS with blunt/standard NACA trailing edge; NASA CFL3D uses Spalart-Allmaras on an altered sharp trailing-edge NACA 0012.",
            "AeroTwin predicts surface pressure (p/rho) without wall shear stress tensor, so predicted Cd_p represents pressure drag only, not total skin-friction + pressure drag.",
            "Ladson CP_Ladson.dat is at Mach 0.30 and AR=1.333 (noted as non-2D by NASA TMR); Gregory CP_Gregory_expdata.dat is at Re=2.88M and digitized.",
            "Angles > 15 deg (post-stall in Ladson data at 18-19 deg) are outside the AirfRANS [-5, 15] deg training envelope.",
        ],
        "quantitative_metrics": {
            "cl_mae_vs_cfl3d_sa_0_10_15": round(cl_mae_vs_cfl3d, 5),
            "cl_mae_vs_ladson_120grit_in_range": round(cl_mae_vs_ladson, 5),
            "cl_comparison_0_10_15": [
                {"alpha_deg": float(a), "cfl3d_sa_cl": float(c), "aerotwin_cl": float(p)}
                for a, c, p in zip([0.0, 10.0, 15.0], cfl_cl_0_10_15, pred_cl_0_10_15)
            ],
        },
        "series": {
            "aerotwin": {"alpha": alphas_sweep, "cl": pred_cl, "cd_p": pred_cdp},
            "ladson_120grit": {
                "alpha": ladson_120[:, 0].tolist(),
                "cl": ladson_120[:, 1].tolist(),
                "cd_total": ladson_120[:, 2].tolist(),
            },
            "cfl3d_sa": {
                "alpha": cfl_clcd[:, 0].tolist(),
                "cl": cfl_clcd[:, 1].tolist(),
                "cd_total": cfl_clcd[:, 2].tolist(),
            },
            "mccroskey_fit": {
                "alpha": mccroskey[:, 0].tolist(),
                "cl": mccroskey[:, 1].tolist(),
            },
            "cp_alpha10_cfl3d": {
                "x": cfl_cp10[:, 0].tolist(),
                "cp": cfl_cp10[:, 1].tolist(),
            },
            "cp_alpha10_aerotwin": cp_curves["10"],
            "cp_alpha0_aerotwin": cp_curves["0"],
            "cp_alpha15_aerotwin": cp_curves["15"],
            "cp_ladson_m030_qualitative": {
                k: {"x": v[:, 0].tolist(), "cp": v[:, 1].tolist()}
                for k, v in list(ladson_cp_zones.items())[:3]
            },
            "cp_gregory_re288_qualitative": {
                k: {"x": v[:, 0].tolist(), "cp": v[:, 1].tolist()}
                for k, v in list(gregory_cp_zones.items())[:3]
            },
        },
        "plot_path": str(plot_path),
    }

    with (artifacts / "metrics" / "nasa_validation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    out = run_nasa_naca0012_validation()
    print(json.dumps(out["quantitative_metrics"], indent=2))
