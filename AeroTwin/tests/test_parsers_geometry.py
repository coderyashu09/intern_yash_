"""Tests for dataset parsers, airfoil geometry engine, SDF/normals, and splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.data.parsers import (
    load_all_nasa_validation,
    load_burgers_data,
    load_cylinder_wake_data,
    load_ghia_cavity_data,
    load_uiuc_airfoil,
    parse_uiuc_dat_text,
)
from ml.preprocessing.airfrans_prep import compute_surface_force_coefficients
from ml.preprocessing.geometry import (
    compute_outward_normals,
    compute_signed_distance_and_normals,
    generate_naca4_airfoil,
)
from ml.utils.config import load_config


def test_burgers_and_cylinder_parsers():
    b = load_burgers_data()
    assert b["x"].shape == (256,)
    assert b["t"].shape == (100,)
    assert b["usol"].shape == (256, 100)
    assert np.isfinite(b["usol"]).all()

    c = load_cylinder_wake_data()
    assert c["X_star"].shape == (5000, 2)
    assert c["U_star"].shape == (5000, 2, 200)
    assert c["p_star"].shape == (5000, 200)
    assert np.isfinite(c["U_star"]).all()


def test_nasa_and_ghia_parsers():
    ghia = load_ghia_cavity_data()
    assert ghia["is_experimental"] is False
    assert 100 in ghia["profiles"] and 1000 in ghia["profiles"]

    nasa = load_all_nasa_validation()
    assert len(nasa) == 11
    assert "CLCD_Ladson_expdata.dat" in nasa
    assert "n0012clcd_cfl3d_sa.dat" in nasa


def test_uiuc_parser_selig_and_lednicer():
    g = load_uiuc_airfoil("n0012")
    assert g.n_points > 50
    assert abs(g.max_thickness_ratio - 0.12) < 0.01
    assert abs(g.max_camber_ratio) < 0.005

    lednicer = """TEST LEDNICER
3. 3.
0.0 0.0
0.5 0.06
1.0 0.0
0.0 0.0
0.5 -0.06
1.0 0.0
"""
    g2 = parse_uiuc_dat_text(lednicer, airfoil_id="led_test")
    assert g2.format_detected == "lednicer"
    assert g2.n_points == 5


def test_sdf_normals_and_force_integration():
    pts = generate_naca4_airfoil(0.0, 0.0, 12.0, n_points=81)
    nrm = compute_outward_normals(pts)
    # Check outward orientation: dot with radial vector from centroid (0.4, 0) should be positive on average
    dot = np.mean((pts[:, 0] - 0.4) * nrm[:, 0] + pts[:, 1] * nrm[:, 1])
    assert dot > 0.0

    # Point far outside (0.5, 0.5) should have positive SDF; interior (0.3, 0.0) negative SDF
    sdf, _ = compute_signed_distance_and_normals(np.array([[0.5, 0.5], [0.3, 0.0]]), pts)
    assert sdf[0] > 0.3
    assert sdf[1] < 0.0

    # Uniform pressure on closed airfoil -> zero net force
    lines = np.column_stack([np.arange(len(pts)), np.roll(np.arange(len(pts)), -1)])
    cl, cd = compute_surface_force_coefficients(pts, lines, nrm, np.ones(len(pts)) * 100.0, u_inf=50.0, alpha_deg=5.0)
    assert abs(cl) < 1e-4 and abs(cd) < 1e-4


def test_leakage_free_airfrans_splits():
    cfg = load_config()
    sp_path = Path(cfg["paths"]["splits_dir"]) / "airfrans_splits.json"
    assert sp_path.is_file()
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    for name in ["full", "scarce", "reynolds", "aoa"]:
        tr = set(sp[name]["train"])
        va = set(sp[name]["val"])
        te = set(sp[name]["test"])
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
