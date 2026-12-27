"""2D Airfoil geometry utilities: resampling, surface normals, signed distance, and AoA rotation."""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath


def close_airfoil_polygon(points: np.ndarray) -> np.ndarray:
    """Ensure polygon is closed (first point == last point)."""
    pts = np.asarray(points, dtype=np.float64)
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-8:
        pts = np.vstack([pts, pts[0:1]])
    return pts


def compute_outward_normals(points: np.ndarray) -> np.ndarray:
    """Compute outward unit normals at each vertex of a closed 2D airfoil curve.

    Assumes standard Selig order (upper TE -> LE -> lower TE), which is
    counter-clockwise around the airfoil interior, so outward normal is
    (-tangent_y, tangent_x) for CCW or flipped automatically using signed area.
    """
    pts = np.asarray(points, dtype=np.float64)
    # Signed area (shoelace): >0 means CCW, <0 means CW
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)

    # Central tangent along closed curve
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    tang = next_p - prev_p
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(norms, 1e-12)

    if area >= 0:
        # CCW: outward right-hand normal = (ty, -tx)
        normals = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    else:
        # CW: outward left-hand normal = (-ty, tx)
        normals = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(n_len, 1e-12)


def compute_signed_distance_and_normals(
    query_xy: np.ndarray,
    airfoil_pts: np.ndarray,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed distance (>0 outside, <0 inside) and nearest outward normal at query_xy.

    Matches AirfRANS convention where sdf = -implicit_distance >= 0 outside the airfoil.
    """
    poly = close_airfoil_polygon(airfoil_pts)
    seg_a = poly[:-1]  # (M, 2)
    seg_b = poly[1:]   # (M, 2)
    seg_ab = seg_b - seg_a  # (M, 2)
    seg_len2 = np.sum(seg_ab * seg_ab, axis=1)  # (M,)
    seg_len2 = np.maximum(seg_len2, 1e-16)

    # Segment outward normals
    x = poly[:-1, 0]
    y = poly[:-1, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area >= 0:
        seg_n = np.stack([seg_ab[:, 1], -seg_ab[:, 0]], axis=1)
    else:
        seg_n = np.stack([-seg_ab[:, 1], seg_ab[:, 0]], axis=1)
    seg_n = seg_n / np.maximum(np.linalg.norm(seg_n, axis=1, keepdims=True), 1e-12)

    q = np.asarray(query_xy, dtype=np.float64)
    n_q = len(q)
    sdf_out = np.empty(n_q, dtype=np.float64)
    normals_out = np.empty((n_q, 2), dtype=np.float64)

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        qc = q[start:end]  # (C, 2)
        # Vector from seg_a to qc: (C, M, 2)
        ap = qc[:, None, :] - seg_a[None, :, :]
        t = np.sum(ap * seg_ab[None, :, :], axis=2) / seg_len2[None, :]
        t = np.clip(t, 0.0, 1.0)
        closest = seg_a[None, :, :] + t[:, :, None] * seg_ab[None, :, :]
        diff = qc[:, None, :] - closest
        dist2 = np.sum(diff * diff, axis=2)  # (C, M)
        min_idx = np.argmin(dist2, axis=1)
        min_dist = np.sqrt(dist2[np.arange(end - start), min_idx])

        # Robust C-backed point-in-polygon check (handles collinear TE/LE vertices cleanly)
        poly_path = MplPath(poly)
        inside = poly_path.contains_points(qc)

        sdf_out[start:end] = np.where(inside, -min_dist, min_dist)
        normals_out[start:end] = seg_n[min_idx]

    return sdf_out, normals_out


def generate_naca4_airfoil(m_pct: float, p_tenths: float, t_pct: float, n_points: int = 121) -> np.ndarray:
    """Generate analytical NACA 4-digit airfoil coordinates in Selig order."""
    m = m_pct / 100.0
    p = p_tenths / 10.0
    t = t_pct / 100.0
    beta = np.linspace(0.0, np.pi, n_points)
    xc = 0.5 * (1.0 - np.cos(beta))

    # Closed trailing edge standard NACA formula (-0.1036 instead of -0.1015)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(xc)
        dyc = np.zeros_like(xc)
    else:
        yc = np.where(
            xc < p,
            m / (p**2) * (2 * p * xc - xc**2),
            m / ((1 - p) ** 2) * ((1 - 2 * p) + 2 * p * xc - xc**2),
        )
        dyc = np.where(
            xc < p,
            2 * m / (p**2) * (p - xc),
            2 * m / ((1 - p) ** 2) * (p - xc),
        )
    theta = np.arctan(dyc)
    xu = xc - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = xc + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    upper = np.stack([xu[::-1], yu[::-1]], axis=1)
    lower = np.stack([xl[1:], yl[1:]], axis=1)
    return np.vstack([upper, lower])


def build_airfoil_surrounding_grid(
    airfoil_pts: np.ndarray,
    x_bounds: tuple[float, float] = (-0.8, 2.2),
    y_bounds: tuple[float, float] = (-1.0, 1.0),
    nx: int = 120,
    ny: int = 80,
) -> dict[str, np.ndarray]:
    """Create a 2D field evaluation grid around an airfoil with SDF and normals."""
    xs = np.linspace(x_bounds[0], x_bounds[1], nx)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny)
    gx, gy = np.meshgrid(xs, ys)
    query = np.stack([gx.ravel(), gy.ravel()], axis=1)
    sdf, normals = compute_signed_distance_and_normals(query, airfoil_pts)
    outside_mask = sdf >= 0.0
    return {
        "xs": xs,
        "ys": ys,
        "grid_shape": (ny, nx),
        "xy": query,
        "sdf": sdf,
        "normals": normals,
        "outside_mask": outside_mask,
    }
