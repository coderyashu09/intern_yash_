"""Reproducible Exploratory Data Analysis (EDA) pipeline for AeroTwin datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.data.parsers import (
    load_all_nasa_validation,
    load_burgers_data,
    load_cylinder_wake_data,
    load_ghia_cavity_data,
    parse_uiuc_dat_text,
)
from ml.preprocessing.airfrans_prep import parse_case_name
from ml.utils.config import load_config


def run_reproducible_eda() -> dict[str, Any]:
    """Generate comprehensive EDA metrics, UIUC geometry index, and high-res plots."""
    cfg = load_config()
    paths = cfg["paths"]
    meta_dir = Path(paths["metadata_dir"])
    plots_dir = Path(paths["artifacts_dir"]) / "plots"
    meta_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. AirfRANS manifest-level distributions across all 1,000 cases
    with Path(paths["airfrans_manifest"]).open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    unique_cases = sorted({c for cases in manifest.values() for c in cases})
    metas = [parse_case_name(c) for c in unique_cases]

    u_infs = np.array([m.u_inf for m in metas])
    alphas = np.array([m.alpha_deg for m in metas])
    res = np.array([m.reynolds for m in metas])
    series_4 = sum(1 for m in metas if m.naca_series == "4-digit")
    series_5 = sum(1 for m in metas if m.naca_series == "5-digit")

    # 2. Index all 1,684 UIUC airfoils safely
    uiuc_dir = Path(paths["uiuc_dir"])
    uiuc_records: list[dict[str, Any]] = []
    uiuc_failures: list[dict[str, str]] = []
    for dat_path in sorted(uiuc_dir.glob("*.dat")):
        try:
            g = parse_uiuc_dat_text(dat_path.read_text(encoding="utf-8", errors="replace"), airfoil_id=dat_path.stem)
            uiuc_records.append(
                {
                    "id": g.id,
                    "name": g.name,
                    "format": g.format_detected,
                    "n_points": g.n_points,
                    "max_thickness_ratio": round(g.max_thickness_ratio, 5),
                    "max_thickness_x": round(g.max_thickness_x, 4),
                    "max_camber_ratio": round(g.max_camber_ratio, 5),
                    "trailing_edge_gap": round(g.trailing_edge_gap, 6),
                }
            )
        except Exception as exc:
            uiuc_failures.append({"id": dat_path.stem, "error": str(exc)})

    with (meta_dir / "uiuc_index.json").open("w", encoding="utf-8") as f:
        json.dump({"count": len(uiuc_records), "failures": uiuc_failures, "airfoils": uiuc_records}, f, indent=2)

    # 3. Burgers, Cylinder Wake, Ghia, NASA summary
    burgers = load_burgers_data()
    cyl = load_cylinder_wake_data()
    ghia = load_ghia_cavity_data()
    nasa = load_all_nasa_validation()

    # 4. Generate high-res AirfRANS parameter distribution plot
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    axes[0].hist(res / 1e6, bins=25, color="#38bdf8", edgecolor="#0f172a")
    axes[0].set_title("AirfRANS Reynolds Distribution (N=1,000)")
    axes[0].set_xlabel("Reynolds Number (x10^6)")
    axes[0].set_ylabel("Simulations")

    axes[1].hist(alphas, bins=25, color="#22d3ee", edgecolor="#0f172a")
    axes[1].set_title("Angle of Attack Distribution")
    axes[1].set_xlabel("Alpha (deg)")

    sc = axes[2].scatter(res / 1e6, alphas, c=u_infs, cmap="viridis", s=14, alpha=0.8)
    axes[2].set_title("Operating Envelope (Re vs Alpha)")
    axes[2].set_xlabel("Reynolds Number (x10^6)")
    axes[2].set_ylabel("Alpha (deg)")
    fig.colorbar(sc, ax=axes[2], label="U_inf (m/s)")
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_airfrans_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 5. UIUC thickness vs camber plot
    thick = np.array([r["max_thickness_ratio"] for r in uiuc_records])
    camber = np.array([r["max_camber_ratio"] for r in uiuc_records])
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.scatter(thick * 100.0, camber * 100.0, s=10, alpha=0.65, color="#38bdf8")
    ax.set_title(f"UIUC Airfoil Geometry Space (N={len(uiuc_records)} parsed)")
    ax.set_xlabel("Max Thickness (% chord)")
    ax.set_ylabel("Max Camber (% chord)")
    ax.set_xlim(0, 40)
    ax.set_ylim(-15, 25)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "eda_uiuc_geometry_space.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "airfrans": {
            "total_cases": len(unique_cases),
            "naca_4digit": series_4,
            "naca_5digit": series_5,
            "u_inf_min": float(u_infs.min()),
            "u_inf_max": float(u_infs.max()),
            "alpha_min": float(alphas.min()),
            "alpha_max": float(alphas.max()),
            "reynolds_min": float(res.min()),
            "reynolds_max": float(res.max()),
            "splits": {k: len(v) for k, v in manifest.items()},
        },
        "uiuc": {
            "parsed_count": len(uiuc_records),
            "failed_count": len(uiuc_failures),
            "thickness_ratio_median": float(np.median(thick)) if len(thick) else 0.0,
            "camber_ratio_median": float(np.median(camber)) if len(camber) else 0.0,
        },
        "burgers": {
            "nx": int(len(burgers["x"])),
            "nt": int(len(burgers["t"])),
            "nu": burgers["nu"],
            "u_min": float(burgers["usol"].min()),
            "u_max": float(burgers["usol"].max()),
        },
        "cylinder_wake": {
            "n_points": int(len(cyl["X_star"])),
            "n_timesteps": int(len(cyl["t"])),
            "t_range": [float(cyl["t"].min()), float(cyl["t"].max())],
            "reynolds": cyl["reynolds"],
            "t0_vorticity_points": int(len(cyl["t0_vorticity"]["x"])),
        },
        "ghia_cavity": {
            "reynolds_numbers": ghia["reynolds_numbers"],
            "is_experimental": ghia["is_experimental"],
        },
        "nasa_validation": {
            "file_count": len(nasa),
            "files": list(nasa.keys()),
        },
    }

    with (meta_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    out = run_reproducible_eda()
    print(json.dumps(out, indent=2))
