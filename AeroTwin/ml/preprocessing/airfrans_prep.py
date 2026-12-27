"""AirfRANS lazy chunked preprocessing, leakage-free splitting, and scaler fitting.

Never loads all 1,000 full-resolution simulations into RAM simultaneously.
Each simulation is read, sampled, transformed, and streamed to HDF5 one case at a time.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from ml.utils.config import load_config, set_seed

AIR_NU = 1.562e-5  # m^2/s
CHORD = 1.0        # m


@dataclass
class AirfransCaseMeta:
    """Metadata decoded from AirfRANS folder name."""

    case_id: str
    u_inf: float
    alpha_deg: float
    reynolds: float
    naca_params: list[float]
    naca_series: str


def parse_case_name(case_id: str) -> AirfransCaseMeta:
    """Decode inlet velocity, AoA, Re, and NACA parameters from folder name."""
    # Format: airFoil2D_SST_<U_inf>_<alpha_deg>_<p1>_<p2>_<p3>[_<p4>]
    parts = case_id.split("_")
    u_inf = float(parts[2])
    alpha_deg = float(parts[3])
    naca_params = [float(x) for x in parts[4:]]
    naca_series = "4-digit" if len(naca_params) == 3 else "5-digit"
    reynolds = u_inf * CHORD / AIR_NU
    return AirfransCaseMeta(
        case_id=case_id,
        u_inf=u_inf,
        alpha_deg=alpha_deg,
        reynolds=reynolds,
        naca_params=naca_params,
        naca_series=naca_series,
    )


def compute_surface_force_coefficients(
    pts: np.ndarray,
    lines: np.ndarray,
    normals_out: np.ndarray,
    p_kinematic: np.ndarray,
    u_inf: float,
    alpha_deg: float,
) -> tuple[float, float]:
    """Integrate kinematic surface pressure with outward unit normals to obtain Cl and Cd_p.

    Note: AirfRANS preprocessed VTPs store pressure (P/rho) and no wall shear stress tensor,
    so integrated drag here is pressure drag (Cd_p), NOT total viscous + pressure drag.
    """
    if lines.size == 0:
        return 0.0, 0.0
    p1 = pts[lines[:, 0]]
    p2 = pts[lines[:, 1]]
    ds = np.linalg.norm(p2 - p1, axis=1)
    p_seg = 0.5 * (p_kinematic[lines[:, 0]] + p_kinematic[lines[:, 1]])
    n_seg = 0.5 * (normals_out[lines[:, 0]] + normals_out[lines[:, 1]])
    q = max(0.5 * (u_inf**2), 1e-8)
    # Fluid pressure force on solid: F_p/rho = - integral(p * n_out ds)
    force_xy = -np.sum(p_seg[:, None] * n_seg * ds[:, None], axis=0) / q
    alpha = math.radians(alpha_deg)
    cl = float(-force_xy[0] * math.sin(alpha) + force_xy[1] * math.cos(alpha))
    cd_p = float(force_xy[0] * math.cos(alpha) + force_xy[1] * math.sin(alpha))
    return cl, cd_p


def load_single_airfrans_case(
    case_id: str,
    airfrans_dir: Path,
    n_internal_sample: int | None = None,
    n_surface_sample: int | None = None,
    rng: np.random.Generator | None = None,
    focus_near_airfoil: bool = True,
) -> dict[str, Any]:
    """Load one AirfRANS simulation lazily and return sampled features/targets.

    Features (8D): [x, y, ux_inf, uy_inf, sdf, nx_out, ny_out, re_millions]
    Targets  (4D): [ux, uy, p, nut]
    """
    if rng is None:
        rng = np.random.default_rng(42)

    meta = parse_case_name(case_id)
    cdir = airfrans_dir / case_id
    internal = pv.read(cdir / f"{case_id}_internal.vtu")
    aerofoil = pv.read(cdir / f"{case_id}_aerofoil.vtp")

    pts_int = np.asarray(internal.points[:, :2], dtype=np.float32)
    u_int = np.asarray(internal.point_data["U"][:, :2], dtype=np.float32)
    p_int = np.asarray(internal.point_data["p"], dtype=np.float32)
    nut_int = np.asarray(internal.point_data["nut"], dtype=np.float32)
    # AirfRANS implicit_distance is <= 0 outside airfoil, so sdf = -implicit_distance >= 0
    sdf_int = -np.asarray(internal.point_data["implicit_distance"], dtype=np.float32)
    sdf_int = np.maximum(sdf_int, 0.0)

    pts_surf = np.asarray(aerofoil.points[:, :2], dtype=np.float32)
    # Verified empirically: aerofoil.vtp Normals point inward, so negate for outward normal
    nrm_surf_out = -np.asarray(aerofoil.point_data["Normals"][:, :2], dtype=np.float32)
    n_lens = np.linalg.norm(nrm_surf_out, axis=1, keepdims=True)
    nrm_surf_out = nrm_surf_out / np.maximum(n_lens, 1e-8)
    u_surf = np.asarray(aerofoil.point_data["U"][:, :2], dtype=np.float32)
    p_surf = np.asarray(aerofoil.point_data["p"], dtype=np.float32)
    nut_surf = np.asarray(aerofoil.point_data["nut"], dtype=np.float32)

    lines = np.asarray(aerofoil.lines, dtype=np.int64).reshape(-1, 3)[:, 1:] if aerofoil.n_cells > 0 else np.zeros((0, 2), dtype=np.int64)
    cl_ref, cd_p_ref = compute_surface_force_coefficients(
        pts_surf.astype(np.float64),
        lines,
        nrm_surf_out.astype(np.float64),
        p_surf.astype(np.float64),
        meta.u_inf,
        meta.alpha_deg,
    )

    # Filter internal points to near-airfoil aerodynamic region [-2, 4] x [-1.5, 1.5] when sampling
    if n_internal_sample is not None and n_internal_sample < len(pts_int):
        if focus_near_airfoil:
            near_mask = (
                (pts_int[:, 0] >= -1.5)
                & (pts_int[:, 0] <= 3.5)
                & (pts_int[:, 1] >= -1.2)
                & (pts_int[:, 1] <= 1.2)
            )
            near_idx = np.flatnonzero(near_mask)
            far_idx = np.flatnonzero(~near_mask)
            n_near = min(int(0.85 * n_internal_sample), len(near_idx))
            n_far = min(n_internal_sample - n_near, len(far_idx))
            chosen = np.concatenate(
                [
                    rng.choice(near_idx, size=n_near, replace=False) if n_near > 0 else np.array([], dtype=np.int64),
                    rng.choice(far_idx, size=n_far, replace=False) if n_far > 0 else np.array([], dtype=np.int64),
                ]
            )
        else:
            chosen = rng.choice(len(pts_int), size=n_internal_sample, replace=False)
        pts_int = pts_int[chosen]
        u_int = u_int[chosen]
        p_int = p_int[chosen]
        nut_int = nut_int[chosen]
        sdf_int = sdf_int[chosen]

    if n_surface_sample is not None and n_surface_sample < len(pts_surf):
        s_idx = rng.choice(len(pts_surf), size=n_surface_sample, replace=False)
        pts_surf_s = pts_surf[s_idx]
        nrm_surf_s = nrm_surf_out[s_idx]
        u_surf_s = u_surf[s_idx]
        p_surf_s = p_surf[s_idx]
        nut_surf_s = nut_surf[s_idx]
    else:
        pts_surf_s = pts_surf
        nrm_surf_s = nrm_surf_out
        u_surf_s = u_surf
        p_surf_s = p_surf
        nut_surf_s = nut_surf

    # Compute nearest outward surface normal for internal points via KDTree
    tree = cKDTree(pts_surf)
    _, nn_idx = tree.query(pts_int, k=1)
    nrm_int_out = nrm_surf_out[nn_idx]

    alpha_rad = math.radians(meta.alpha_deg)
    ux_inf = np.float32(meta.u_inf * math.cos(alpha_rad))
    uy_inf = np.float32(meta.u_inf * math.sin(alpha_rad))
    re_m = np.float32(meta.reynolds / 1e6)

    def _make_features(xy: np.ndarray, sdf: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        n = len(xy)
        return np.column_stack(
            [
                xy[:, 0],
                xy[:, 1],
                np.full(n, ux_inf, dtype=np.float32),
                np.full(n, uy_inf, dtype=np.float32),
                sdf.astype(np.float32),
                nrm[:, 0],
                nrm[:, 1],
                np.full(n, re_m, dtype=np.float32),
            ]
        ).astype(np.float32)

    x_int = _make_features(pts_int, sdf_int, nrm_int_out)
    y_int = np.column_stack([u_int[:, 0], u_int[:, 1], p_int, nut_int]).astype(np.float32)

    x_surf = _make_features(pts_surf_s, np.zeros(len(pts_surf_s), dtype=np.float32), nrm_surf_s)
    y_surf = np.column_stack([u_surf_s[:, 0], u_surf_s[:, 1], p_surf_s, nut_surf_s]).astype(np.float32)

    return {
        "meta": meta,
        "cl_ref": cl_ref,
        "cd_p_ref": cd_p_ref,
        "x_int": x_int,
        "y_int": y_int,
        "x_surf": x_surf,
        "y_surf": y_surf,
        "aerofoil_pts": pts_surf,
        "aerofoil_lines": lines,
        "aerofoil_normals_out": nrm_surf_out,
        "aerofoil_p": p_surf,
    }


def create_reproducible_splits(seed: int = 42) -> Path:
    """Create case-level leakage-free train/val/test splits from official manifest.json."""
    cfg = load_config()
    manifest_path = Path(cfg["paths"]["airfrans_manifest"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    rng = np.random.default_rng(seed)

    def _split_train_val(cases: list[str], val_frac: float = 0.1) -> tuple[list[str], list[str]]:
        idx = rng.permutation(len(cases))
        n_val = max(1, int(round(len(cases) * val_frac)))
        val_idx = sorted(idx[:n_val].tolist())
        train_idx = sorted(idx[n_val:].tolist())
        return [cases[i] for i in train_idx], [cases[i] for i in val_idx]

    full_tr, full_val = _split_train_val(manifest["full_train"], 0.1)
    scarce_tr, scarce_val = _split_train_val(manifest["scarce_train"], 0.15)
    re_tr, re_val = _split_train_val(manifest["reynolds_train"], 0.1)
    aoa_tr, aoa_val = _split_train_val(manifest["aoa_train"], 0.1)

    splits = {
        "seed": seed,
        "full": {"train": full_tr, "val": full_val, "test": manifest["full_test"]},
        "scarce": {"train": scarce_tr, "val": scarce_val, "test": manifest["full_test"]},
        "reynolds": {"train": re_tr, "val": re_val, "test": manifest["reynolds_test"]},
        "aoa": {"train": aoa_tr, "val": aoa_val, "test": manifest["aoa_test"]},
    }
    out_path = splits_dir / "airfrans_splits.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return out_path


def preprocess_airfrans_subset_to_hdf5(
    split_name: str = "scarce",
    max_train_cases: int | None = None,
    max_val_cases: int | None = None,
    max_test_cases: int | None = 40,
    points_per_case: int = 2048,
    surface_points_per_case: int = 256,
    seed: int = 42,
    out_filename: str | None = None,
) -> Path:
    """Stream AirfRANS cases into chunked HDF5 and fit normalization scalers on training split only."""
    set_seed(seed)
    cfg = load_config()
    airfrans_dir = Path(cfg["paths"]["airfrans_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_path = Path(cfg["paths"]["splits_dir"]) / "airfrans_splits.json"
    if not splits_path.is_file():
        splits_path = create_reproducible_splits(seed=seed)

    with splits_path.open("r", encoding="utf-8") as f:
        splits = json.load(f)[split_name]

    train_cases = splits["train"][:max_train_cases] if max_train_cases else splits["train"]
    val_cases = splits["val"][:max_val_cases] if max_val_cases else splits["val"]
    test_cases = splits["test"][:max_test_cases] if max_test_cases else splits["test"]

    out_path = processed_dir / (out_filename or f"airfrans_{split_name}.h5")
    rng = np.random.default_rng(seed)

    def _write_group(h5f: h5py.File, grp_name: str, cases: list[str]) -> tuple[np.ndarray, np.ndarray]:
        grp = h5f.create_group(grp_name)
        n_pts = points_per_case + surface_points_per_case
        n_total = len(cases) * n_pts
        x_ds = grp.create_dataset("X", shape=(n_total, 8), dtype=np.float32, chunks=(min(4096, n_total), 8))
        y_ds = grp.create_dataset("Y", shape=(n_total, 4), dtype=np.float32, chunks=(min(4096, n_total), 4))
        is_surf_ds = grp.create_dataset("is_surface", shape=(n_total,), dtype=np.uint8)
        case_idx_ds = grp.create_dataset("case_idx", shape=(n_total,), dtype=np.int32)

        case_meta = []
        offset = 0
        # Accumulate Welford/sum stats for training scaler without loading all data into RAM
        sum_x = np.zeros(8, dtype=np.float64)
        sum_x2 = np.zeros(8, dtype=np.float64)
        sum_y = np.zeros(4, dtype=np.float64)
        sum_y2 = np.zeros(4, dtype=np.float64)
        count = 0

        for idx, cid in enumerate(cases):
            rec = load_single_airfrans_case(
                cid,
                airfrans_dir,
                n_internal_sample=points_per_case,
                n_surface_sample=surface_points_per_case,
                rng=rng,
            )
            x_c = np.vstack([rec["x_int"], rec["x_surf"]])
            y_c = np.vstack([rec["y_int"], rec["y_surf"]])
            s_c = np.concatenate(
                [np.zeros(len(rec["x_int"]), dtype=np.uint8), np.ones(len(rec["x_surf"]), dtype=np.uint8)]
            )
            n_c = len(x_c)
            x_ds[offset : offset + n_c] = x_c
            y_ds[offset : offset + n_c] = y_c
            is_surf_ds[offset : offset + n_c] = s_c
            case_idx_ds[offset : offset + n_c] = idx
            offset += n_c

            sum_x += x_c.astype(np.float64).sum(axis=0)
            sum_x2 += (x_c.astype(np.float64) ** 2).sum(axis=0)
            sum_y += y_c.astype(np.float64).sum(axis=0)
            sum_y2 += (y_c.astype(np.float64) ** 2).sum(axis=0)
            count += n_c

            case_meta.append(
                {
                    "case_id": cid,
                    "u_inf": rec["meta"].u_inf,
                    "alpha_deg": rec["meta"].alpha_deg,
                    "reynolds": rec["meta"].reynolds,
                    "naca_series": rec["meta"].naca_series,
                    "cl_ref": rec["cl_ref"],
                    "cd_p_ref": rec["cd_p_ref"],
                }
            )

        # Resize if any case had slightly fewer points than requested
        if offset < n_total:
            x_ds.resize((offset, 8))
            y_ds.resize((offset, 4))
            is_surf_ds.resize((offset,))
            case_idx_ds.resize((offset,))

        grp.attrs["case_ids"] = json.dumps(cases)
        grp.attrs["case_meta"] = json.dumps(case_meta)
        x_mean = sum_x / max(count, 1)
        x_std = np.sqrt(np.maximum(sum_x2 / max(count, 1) - x_mean**2, 1e-12))
        y_mean = sum_y / max(count, 1)
        y_std = np.sqrt(np.maximum(sum_y2 / max(count, 1) - y_mean**2, 1e-12))
        return np.vstack([x_mean, x_std]), np.vstack([y_mean, y_std])

    with h5py.File(out_path, "w") as h5f:
        x_stats, y_stats = _write_group(h5f, "train", train_cases)
        _write_group(h5f, "val", val_cases)
        _write_group(h5f, "test", test_cases)

        scaler_grp = h5f.create_group("scaler")
        scaler_grp.create_dataset("x_mean", data=x_stats[0].astype(np.float32))
        scaler_grp.create_dataset("x_std", data=x_stats[1].astype(np.float32))
        scaler_grp.create_dataset("y_mean", data=y_stats[0].astype(np.float32))
        scaler_grp.create_dataset("y_std", data=y_stats[1].astype(np.float32))
        h5f.attrs["split_name"] = split_name
        h5f.attrs["feature_names"] = json.dumps(
            ["x", "y", "ux_inf", "uy_inf", "sdf", "nx_out", "ny_out", "re_millions"]
        )
        h5f.attrs["target_names"] = json.dumps(["ux", "uy", "p", "nut"])

    return out_path
