"""Scientific dataset parsers for PINN benchmarks, NASA validation, Ghia cavity, and UIUC airfoils."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from ml.utils.config import load_config


def load_burgers_data(path: str | Path | None = None) -> dict[str, Any]:
    """Load Raissi et al. 1D viscous Burgers shock benchmark (.mat)."""
    if path is None:
        path = load_config()["paths"]["burgers_mat"]
    mat = scipy.io.loadmat(str(path))
    x = np.asarray(mat["x"], dtype=np.float64).reshape(-1)  # (256,)
    t = np.asarray(mat["t"], dtype=np.float64).reshape(-1)  # (100,)
    usol = np.asarray(mat["usol"], dtype=np.float64)  # (256, 100) -> u(x_i, t_j)
    return {
        "x": x,
        "t": t,
        "usol": usol,
        "nu": float(0.01 / np.pi),
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "t_min": float(t.min()),
        "t_max": float(t.max()),
    }


def load_cylinder_wake_data(
    wake_path: str | Path | None = None,
    vorticity_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Raissi et al. 2D incompressible cylinder wake (.mat) and t=0 vorticity."""
    cfg = load_config()
    if wake_path is None:
        wake_path = cfg["paths"]["cylinder_wake_mat"]
    if vorticity_path is None:
        vorticity_path = cfg["paths"]["cylinder_vorticity_mat"]

    mat = scipy.io.loadmat(str(wake_path))
    X_star = np.asarray(mat["X_star"], dtype=np.float64)  # (5000, 2)
    t_star = np.asarray(mat["t"], dtype=np.float64).reshape(-1)  # (200,)
    U_star = np.asarray(mat["U_star"], dtype=np.float64)  # (5000, 2, 200)
    p_star = np.asarray(mat["p_star"], dtype=np.float64)  # (5000, 200)

    vort_mat = scipy.io.loadmat(str(vorticity_path))
    return {
        "X_star": X_star,
        "t": t_star,
        "U_star": U_star,
        "p_star": p_star,
        "reynolds": 100.0,
        "nu": 0.01,
        "rho": 1.0,
        "t0_vorticity": {
            "x": np.asarray(vort_mat["x"], dtype=np.float64).reshape(-1),
            "y": np.asarray(vort_mat["y"], dtype=np.float64).reshape(-1),
            "w": np.asarray(vort_mat["w"], dtype=np.float64).reshape(-1),
            "modes": int(np.asarray(vort_mat["modes"]).item()),
            "nel": int(np.asarray(vort_mat["nel"]).item()),
        },
    }


def load_ghia_cavity_data(path: str | Path | None = None) -> dict[str, Any]:
    """Load Ghia et al. (1982) lid-driven cavity centerline velocities.

    Columns in file:
    [0]=y, [1..5]=u at Re=[100, 1000, 3200, 5000, 10000]
    [6]=x, [7..11]=v at Re=[100, 1000, 3200, 5000, 10000]
    """
    if path is None:
        path = load_config()["paths"]["ghia_dat"]
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()]
            if len(vals) == 12:
                rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64)
    re_list = [100, 1000, 3200, 5000, 10000]
    profiles: dict[int, dict[str, list[float]]] = {}
    for idx, re_val in enumerate(re_list):
        profiles[re_val] = {
            "y": arr[:, 0].tolist(),
            "u": arr[:, 1 + idx].tolist(),
            "x": arr[:, 6].tolist(),
            "v": arr[:, 7 + idx].tolist(),
        }
    return {
        "source": "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3):387-411 (Numerical Multigrid Benchmark)",
        "is_experimental": False,
        "reynolds_numbers": re_list,
        "profiles": profiles,
        "quality_warning": (
            "Transcribed table contains known anomalous cell u=-0.86636 at y=0.4531 for Re=3200; "
            "primary quantitative checks use Re=100 and Re=1000."
        ),
    }


def parse_tecplot_dat(path: Path) -> dict[str, Any]:
    """Parse NASA TMR Tecplot-style .dat files with comments, variables, and multiple zones."""
    comments: list[str] = []
    variables: list[str] = []
    zones: list[dict[str, Any]] = []
    current_zone_name = "default"
    current_rows: list[list[float]] = []

    def _flush_zone() -> None:
        if current_rows:
            zones.append({"name": current_zone_name, "data": np.asarray(current_rows, dtype=np.float64)})

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                comments.append(line.lstrip("#").strip())
                continue
            low = line.lower()
            if low.startswith("variables"):
                variables = re.findall(r'"([^"]+)"', line)
                continue
            if low.startswith("zone"):
                _flush_zone()
                current_rows = []
                m = re.search(r't\s*=\s*"([^"]+)"', line, flags=re.IGNORECASE)
                current_zone_name = m.group(1) if m else line
                continue
            parts = line.split()
            try:
                nums = [float(p) for p in parts]
                current_rows.append(nums)
            except ValueError:
                continue
    _flush_zone()
    return {
        "file": path.name,
        "comments": comments,
        "variables": variables,
        "zones": [
            {
                "name": z["name"],
                "n_points": int(z["data"].shape[0]),
                "n_cols": int(z["data"].shape[1]) if z["data"].ndim == 2 else 1,
                "data": z["data"],
            }
            for z in zones
        ],
    }


def load_all_nasa_validation(nasa_dir: str | Path | None = None) -> dict[str, Any]:
    """Load and structure all 11 NASA NACA 0012 validation files with condition metadata."""
    if nasa_dir is None:
        nasa_dir = load_config()["paths"]["nasa_dir"]
    base = Path(nasa_dir)

    catalog_meta = {
        "CLCD_Ladson_expdata.dat": {
            "kind": "experimental",
            "title": "Ladson (NASA TM 4074, 1988) Experimental Cl & Cd",
            "reynolds": 6.0e6,
            "mach": 0.15,
            "transition": "tripped (80/120/180 grit)",
            "digitized": False,
        },
        "CP_Ladson.dat": {
            "kind": "experimental",
            "title": "Ladson, Hill & Johnson (NASA TM 100526, 1987) Surface Cp",
            "reynolds": 6.0e6,
            "mach": 0.30,
            "transition": "free/tripped (aspect ratio 1.333 note)",
            "digitized": False,
        },
        "CP_Gregory_expdata.dat": {
            "kind": "experimental",
            "title": "Gregory & O'Reilly (NASA R&M 3726, 1970) Upper Surface Cp",
            "reynolds": 2.88e6,
            "mach": 0.16,
            "transition": "free",
            "digitized": True,
        },
        "CL_Gregory_expdata.dat": {
            "kind": "experimental",
            "title": "Gregory & O'Reilly Experimental Cl (Digitized)",
            "reynolds": 2.88e6,
            "mach": 0.16,
            "transition": "free",
            "digitized": True,
        },
        "0012.abbottdata.cl.dat": {
            "kind": "experimental_digitized",
            "title": "Abbott & von Doenhoff Cl (Digitized)",
            "reynolds": 6.0e6,
            "mach": 0.17,
            "transition": "smooth/standard roughness",
            "digitized": True,
        },
        "0012.abbottdata.cd.dat": {
            "kind": "experimental_digitized",
            "title": "Abbott & von Doenhoff Cd vs Cl (Digitized)",
            "reynolds": 6.0e6,
            "mach": 0.17,
            "transition": "smooth/standard roughness",
            "digitized": True,
        },
        "0012.mccroskeydata.cl.dat": {
            "kind": "published_fit",
            "title": "McCroskey (AGARD CP-429, 1988) Best-Fit Lift Slope",
            "reynolds": 6.0e6,
            "mach": 0.15,
            "transition": "correlation",
            "digitized": False,
        },
        "n0012clcd_cfl3d_sa.dat": {
            "kind": "cfd_reference",
            "title": "NASA CFL3D Spalart-Allmaras Reference Cl & Cd (897x257 grid)",
            "reynolds": 6.0e6,
            "mach": 0.15,
            "transition": "fully turbulent",
            "digitized": False,
        },
        "n0012cp_cfl3d_sa.dat": {
            "kind": "cfd_reference",
            "title": "NASA CFL3D Spalart-Allmaras Reference Surface Cp",
            "reynolds": 6.0e6,
            "mach": 0.15,
            "transition": "fully turbulent",
            "digitized": False,
        },
        "n0012cf_cfl3d_sa.dat": {
            "kind": "cfd_reference",
            "title": "NASA CFL3D Spalart-Allmaras Reference Skin Friction Cf",
            "reynolds": 6.0e6,
            "mach": 0.15,
            "transition": "fully turbulent",
            "digitized": False,
        },
        "n0012points_superbig_clust_fix.dat": {
            "kind": "geometry",
            "title": "NASA TMR Sharp-Trailing-Edge NACA 0012 Surface Coordinates",
            "reynolds": None,
            "mach": None,
            "transition": None,
            "digitized": False,
        },
    }

    datasets: dict[str, Any] = {}
    for fname, meta in catalog_meta.items():
        fpath = base / fname
        if fpath.is_file():
            parsed = parse_tecplot_dat(fpath)
            datasets[fname] = {**meta, **parsed}
    return datasets


@dataclass
class AirfoilGeometry:
    """Parsed, normalized 2D airfoil geometry in Selig order (upper TE -> LE -> lower TE)."""

    id: str
    name: str
    format_detected: str
    points: np.ndarray  # (N, 2) normalized chord [0, 1]
    upper_surface: np.ndarray
    lower_surface: np.ndarray
    chord: float
    max_thickness_ratio: float
    max_thickness_x: float
    max_camber_ratio: float
    max_camber_x: float
    leading_edge: tuple[float, float]
    trailing_edge_gap: float
    n_points: int


def parse_uiuc_dat_text(text: str, airfoil_id: str = "custom") -> AirfoilGeometry:
    """Parse Selig or Lednicer airfoil coordinate text into normalized AirfoilGeometry."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 4:
        raise ValueError(f"Airfoil '{airfoil_id}' has insufficient coordinate lines ({len(lines)}).")

    name = lines[0]
    coords: list[list[float]] = []
    for ln in lines[1:]:
        parts = ln.replace(",", " ").split()
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                if np.isfinite(x) and np.isfinite(y):
                    coords.append([x, y])
            except ValueError:
                continue

    if len(coords) < 6:
        raise ValueError(f"Airfoil '{airfoil_id}' has fewer than 6 valid coordinate pairs.")

    pts = np.asarray(coords, dtype=np.float64)

    # Detect Lednicer format: first numeric line is point counts like (35.0, 35.0)
    fmt = "selig"
    if pts[0, 0] > 2.0 and pts[0, 1] > 2.0 and len(pts) >= 6:
        n_up = int(round(pts[0, 0]))
        n_lo = int(round(pts[0, 1]))
        body = pts[1:]
        if n_up + n_lo == len(body) and n_up >= 3 and n_lo >= 3:
            fmt = "lednicer"
            up = body[:n_up][::-1]  # convert LE->TE to TE->LE
            lo = body[n_up:]
            # Avoid duplicating LE if both start at (0,0)
            if np.linalg.norm(up[-1] - lo[0]) < 1e-8:
                pts = np.vstack([up, lo[1:]])
            else:
                pts = np.vstack([up, lo])

    # Remove consecutive exact/near duplicates (keep intentional TE closure)
    cleaned = [pts[0]]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - cleaned[-1]) > 1e-9:
            cleaned.append(pts[i])
    pts = np.asarray(cleaned, dtype=np.float64)

    # Normalize chord to [0, 1] using min_x and max_x
    min_x = float(pts[:, 0].min())
    max_x = float(pts[:, 0].max())
    raw_chord = max_x - min_x
    if raw_chord <= 1e-8:
        raise ValueError(f"Airfoil '{airfoil_id}' has degenerate zero chord.")

    le_idx = int(np.argmin(pts[:, 0]))
    pts_norm = pts.copy()
    pts_norm[:, 0] = (pts[:, 0] - min_x) / raw_chord
    pts_norm[:, 1] = (pts[:, 1] - pts[le_idx, 1]) / raw_chord

    # Ensure Selig ordering (upper TE -> LE -> lower TE)
    le_idx = int(np.argmin(pts_norm[:, 0]))
    seg1 = pts_norm[: le_idx + 1]
    seg2 = pts_norm[le_idx:]
    if len(seg1) >= 2 and len(seg2) >= 2:
        if np.mean(seg1[:, 1]) < np.mean(seg2[:, 1]):
            # Swap orientation if lower surface came first
            pts_norm = pts_norm[::-1].copy()
            le_idx = int(np.argmin(pts_norm[:, 0]))
            seg1 = pts_norm[: le_idx + 1]
            seg2 = pts_norm[le_idx:]
    upper = seg1[::-1]  # LE -> TE
    lower = seg2        # LE -> TE

    # Compute thickness and camber on common x grid
    x_grid = np.linspace(0.0, 1.0, 101)
    u_x, u_idx = np.unique(upper[:, 0], return_index=True)
    l_x, l_idx = np.unique(lower[:, 0], return_index=True)
    if len(u_x) >= 3 and len(l_x) >= 3:
        yu = np.interp(x_grid, u_x, upper[u_idx, 1])
        yl = np.interp(x_grid, l_x, lower[l_idx, 1])
        thickness = np.maximum(yu - yl, 0.0)
        camber = 0.5 * (yu + yl)
        t_idx = int(np.argmax(thickness))
        c_idx = int(np.argmax(np.abs(camber)))
        max_t = float(thickness[t_idx])
        max_tx = float(x_grid[t_idx])
        max_c = float(camber[c_idx])
        max_cx = float(x_grid[c_idx])
    else:
        max_t = float(pts_norm[:, 1].max() - pts_norm[:, 1].min())
        max_tx = 0.3
        max_c = 0.0
        max_cx = 0.5

    te_gap = float(np.linalg.norm(pts_norm[0] - pts_norm[-1]))
    return AirfoilGeometry(
        id=airfoil_id,
        name=name,
        format_detected=fmt,
        points=pts_norm,
        upper_surface=upper,
        lower_surface=lower,
        chord=1.0,
        max_thickness_ratio=max_t,
        max_thickness_x=max_tx,
        max_camber_ratio=max_c,
        max_camber_x=max_cx,
        leading_edge=(float(pts_norm[le_idx, 0]), float(pts_norm[le_idx, 1])),
        trailing_edge_gap=te_gap,
        n_points=int(len(pts_norm)),
    )


def load_uiuc_airfoil(airfoil_id: str, uiuc_dir: str | Path | None = None) -> AirfoilGeometry:
    """Load and parse a specific UIUC airfoil by stem ID (e.g., 'n0012')."""
    if uiuc_dir is None:
        uiuc_dir = load_config()["paths"]["uiuc_dir"]
    safe_id = Path(airfoil_id).stem
    path = Path(uiuc_dir) / f"{safe_id}.dat"
    if not path.is_file():
        raise FileNotFoundError(f"UIUC airfoil '{safe_id}' not found.")
    return parse_uiuc_dat_text(path.read_text(encoding="utf-8", errors="replace"), airfoil_id=safe_id)
