"""Phase 1 Workspace Audit & Dataset Integrity Verification.

Computes SHA-256 checksums, verifies AirfRANS simulation completeness, checks
PINN benchmark files, NASA validation files, UIUC airfoil coordinates, and
Ghia cavity benchmark, and emits data/metadata/audit_report.json plus DATA_SOURCES.md.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import scipy.io

from ml.utils.config import inspect_hardware, load_config


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file using streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def audit_airfrans(airfrans_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify manifest splits, 1,000 simulation folders, VTK completeness, and sample fields."""
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_hash = sha256_file(manifest_path)
    split_counts = {k: len(v) for k, v in manifest.items()}
    unique_cases = sorted({case for cases in manifest.values() for case in cases})

    missing_folders: list[str] = []
    incomplete_folders: list[dict[str, Any]] = []
    total_bytes = 0
    case_records: list[dict[str, Any]] = []

    for case in unique_cases:
        cdir = airfrans_dir / case
        if not cdir.is_dir():
            missing_folders.append(case)
            continue
        expected_files = [
            cdir / f"{case}_internal.vtu",
            cdir / f"{case}_aerofoil.vtp",
            cdir / f"{case}_freestream.vtp",
        ]
        missing_files = [p.name for p in expected_files if not p.is_file() or p.stat().st_size == 0]
        if missing_files:
            incomplete_folders.append({"case": case, "missing_or_empty": missing_files})
        sizes = {p.name: p.stat().st_size for p in expected_files if p.is_file()}
        total_bytes += sum(sizes.values())
        case_records.append({"case": case, "sizes": sizes})

    # Inspect 3 deterministic sample simulations across splits to verify VTU/VTP schemas
    sample_cases = [unique_cases[0], unique_cases[len(unique_cases) // 2], unique_cases[-1]]
    sample_schemas: list[dict[str, Any]] = []
    for case in sample_cases:
        cdir = airfrans_dir / case
        internal = pv.read(cdir / f"{case}_internal.vtu")
        aerofoil = pv.read(cdir / f"{case}_aerofoil.vtp")
        freestream = pv.read(cdir / f"{case}_freestream.vtp")

        internal_stats = {}
        for arr_name in internal.point_data.keys():
            arr = np.asarray(internal.point_data[arr_name], dtype=np.float64)
            internal_stats[arr_name] = {
                "shape": list(arr.shape),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "nan_count": int(np.isnan(arr).sum()),
                "inf_count": int(np.isinf(arr).sum()),
            }
        sample_schemas.append(
            {
                "case": case,
                "internal_n_points": int(internal.n_points),
                "internal_n_cells": int(internal.n_cells),
                "internal_arrays": list(internal.point_data.keys()),
                "internal_stats": internal_stats,
                "aerofoil_n_points": int(aerofoil.n_points),
                "aerofoil_arrays": list(aerofoil.point_data.keys()),
                "freestream_n_points": int(freestream.n_points),
                "freestream_arrays": list(freestream.point_data.keys()),
            }
        )

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "split_counts": split_counts,
        "unique_cases_in_manifest": len(unique_cases),
        "verified_complete_cases": len(unique_cases) - len(missing_folders) - len(incomplete_folders),
        "missing_folders": missing_folders,
        "incomplete_folders": incomplete_folders,
        "total_vtk_size_gb": round(total_bytes / (1024**3), 3),
        "sample_schemas": sample_schemas,
    }


def audit_mat_benchmarks(burgers_path: Path, wake_path: Path, vort_path: Path) -> dict[str, Any]:
    """Verify Burgers and cylinder wake MAT files, shapes, and NaN/Inf absence."""
    results: dict[str, Any] = {}
    for label, path in [
        ("burgers_shock", burgers_path),
        ("cylinder_nektar_wake", wake_path),
        ("cylinder_nektar_t0_vorticity", vort_path),
    ]:
        mat = scipy.io.loadmat(path)
        arrays = {}
        for k, v in mat.items():
            if k.startswith("__"):
                continue
            arr = np.asarray(v)
            nan_cnt = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.number) else 0
            inf_cnt = int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.number) else 0
            arrays[k] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "nan_count": nan_cnt,
                "inf_count": inf_cnt,
            }
        results[label] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "arrays": arrays,
        }
    return results


def audit_directory_files(directory: Path, pattern: str = "*") -> dict[str, Any]:
    """Audit all matching files in a directory with SHA-256 and size metadata."""
    files = sorted(p for p in directory.rglob(pattern) if p.is_file())
    records = []
    agg = hashlib.sha256()
    total_size = 0
    for p in files:
        digest = sha256_file(p)
        sz = p.stat().st_size
        total_size += sz
        agg.update(f"{p.name}:{sz}:{digest}\n".encode("utf-8"))
        records.append({"name": p.name, "size_bytes": sz, "sha256": digest})
    return {
        "directory": str(directory),
        "file_count": len(files),
        "total_size_bytes": total_size,
        "aggregate_sha256": agg.hexdigest(),
        "files": records if len(records) <= 50 else records[:10],
    }


def write_data_sources_md(audit: dict[str, Any], out_path: Path) -> None:
    """Write human-readable DATA_SOURCES.md with provenance, licenses, and hashes."""
    af = audit["airfrans"]
    mats = audit["pinn_benchmarks"]
    nasa = audit["nasa_naca0012"]
    uiuc = audit["uiuc_airfoils"]
    ghia = audit["ghia_cavity"]

    lines = [
        "# AeroTwin — Dataset Provenance, Integrity & Licensing",
        "",
        f"Audited UTC: `{audit['audited_at_utc']}`",
        "",
        "All original datasets are stored under `D:\\AeroPnn` and treated as strictly read-only.",
        "",
        "## 1. AirfRANS (Core Aerodynamic Steady RANS Dataset)",
        "- **Source**: Bonnet et al., *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions*, NeurIPS 2022 Datasets and Benchmarks Track (arXiv:2212.07564).",
        "- **License**: ODbL-1.0 (Open Database License).",
        f"- **Manifest SHA-256**: `{af['manifest_sha256']}`",
        f"- **Verified Simulations**: {af['verified_complete_cases']} / {af['unique_cases_in_manifest']} complete (`_internal.vtu`, `_aerofoil.vtp`, `_freestream.vtp`), total {af['total_vtk_size_gb']} GiB.",
        f"- **Official Splits**: `full_train`={af['split_counts']['full_train']}, `full_test`={af['split_counts']['full_test']}, `scarce_train`={af['split_counts']['scarce_train']}, `reynolds_train`={af['split_counts']['reynolds_train']}, `reynolds_test`={af['split_counts']['reynolds_test']}, `aoa_train`={af['split_counts']['aoa_train']}, `aoa_test`={af['split_counts']['aoa_test']}.",
        "- **Units & Conventions**: Velocity `U` (m/s), kinematic pressure `p = P/rho` (m^2/s^2), turbulent kinematic viscosity `nut` (m^2/s), `implicit_distance` (m, negative outside airfoil). Air kinematic viscosity `nu = 1.562e-5 m^2/s`, chord `c = 1.0 m`.",
        "",
        "## 2. Raissi et al. PINN Benchmarks",
        "- **Source**: Raissi, Perdikaris & Karniadakis (2019), *Physics-informed neural networks*, J. Comput. Phys. 378:686-707 (arXiv:1711.10561 / 1711.10566).",
        "- **Code/Data Provenance**: Original `.mat` benchmark data from `maziarraissi/PINNs` (MIT License); all AeroTwin PINN implementations are written independently.",
        f"- **Burgers (`burgers_shock.mat`)**: {mats['burgers_shock']['size_bytes']} bytes, SHA-256 `{mats['burgers_shock']['sha256']}`.",
        f"- **Cylinder Wake (`cylinder_nektar_wake.mat`)**: {mats['cylinder_nektar_wake']['size_bytes']} bytes, SHA-256 `{mats['cylinder_nektar_wake']['sha256']}`.",
        f"- **Cylinder t=0 Vorticity (`cylinder_nektar_t0_vorticity.mat`)**: {mats['cylinder_nektar_t0_vorticity']['size_bytes']} bytes, SHA-256 `{mats['cylinder_nektar_t0_vorticity']['sha256']}`.",
        "",
        "## 3. NASA Turbulence Modeling Resource — NACA 0012 Validation",
        "- **Source**: NASA Langley Turbulence Modeling Resource (`https://tmbwg.github.io/turbmodels/naca0012_val.html`, US Government work / public domain).",
        "- **Contents**: Experimental wind-tunnel measurements (Ladson TM 4074, Gregory & O'Reilly R&M 3726, Abbott & von Doenhoff, McCroskey AGARD CP-429) and NASA CFL3D Spalart-Allmaras CFD reference curves.",
        f"- **Files Verified**: {nasa['file_count']} files ({nasa['total_size_bytes']} bytes), aggregate SHA-256 `{nasa['aggregate_sha256']}`.",
        "- **Scientific Caution**: Operating conditions (Mach 0.15/0.30, Re 2.88M/6.0M, tripped vs free transition, sharp TE vs blunt TE) must match before quantitative comparison.",
        "",
        "## 4. UIUC Airfoil Coordinates Database",
        "- **Source**: University of Illinois Urbana-Champaign Applied Aerodynamics Group (`https://m-selig.ae.illinois.edu/ads/coord_database.html`).",
        f"- **Files Verified**: {uiuc['file_count']} `.dat` files ({uiuc['total_size_bytes']} bytes), aggregate SHA-256 `{uiuc['aggregate_sha256']}`.",
        "- **Scientific Caution**: Geometry coordinates only; no CFD ground-truth labels are included.",
        "",
        "## 5. Ghia et al. (1982) Lid-Driven Cavity Benchmark",
        "- **Source**: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3):387-411 (numerical finite-difference multigrid reference, NOT wind-tunnel experimental data).",
        f"- **File**: {ghia['size_bytes']} bytes, SHA-256 `{ghia['sha256']}`.",
        "- **Known Transcription Note**: The raw transcription contains an anomalous entry `-0.86636` at `y=0.4531, Re=3200`; Re=100, 400, 1000 profiles are unaffected and used for primary validation.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_audit() -> dict[str, Any]:
    """Execute complete Phase 1 audit and persist outputs."""
    cfg = load_config()
    paths = cfg["paths"]
    app_root = Path(paths["app_root"])
    meta_dir = Path(paths["metadata_dir"])
    meta_dir.mkdir(parents=True, exist_ok=True)

    ghia_path = Path(paths["ghia_dat"])
    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": inspect_hardware(),
        "airfrans": audit_airfrans(Path(paths["airfrans_dir"]), Path(paths["airfrans_manifest"])),
        "pinn_benchmarks": audit_mat_benchmarks(
            Path(paths["burgers_mat"]),
            Path(paths["cylinder_wake_mat"]),
            Path(paths["cylinder_vorticity_mat"]),
        ),
        "nasa_naca0012": audit_directory_files(Path(paths["nasa_dir"]), "*.dat"),
        "uiuc_airfoils": audit_directory_files(Path(paths["uiuc_dir"]), "*.dat"),
        "ghia_cavity": {
            "path": str(ghia_path),
            "size_bytes": ghia_path.stat().st_size,
            "sha256": sha256_file(ghia_path),
        },
    }

    report_path = meta_dir / "audit_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    write_data_sources_md(audit, app_root / "DATA_SOURCES.md")
    return audit


if __name__ == "__main__":
    result = run_audit()
    print(
        json.dumps(
            {
                "hardware": result["hardware"],
                "airfrans_complete": result["airfrans"]["verified_complete_cases"],
                "nasa_files": result["nasa_naca0012"]["file_count"],
                "uiuc_files": result["uiuc_airfoils"]["file_count"],
            },
            indent=2,
        )
    )
