"""Scientific report generation (PDF via ReportLab, CSV, JSON, and VTK legacy ASCII)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_experiment_json(payload: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_experiment_csv(sim_result: dict[str, Any], out_path: Path) -> Path:
    """Export airfoil surface Cp and coordinates as CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    surf = sim_result.get("surface", {})
    xs = surf.get("x", [])
    ys = surf.get("y", [])
    cps = surf.get("cp", [])
    ps = surf.get("p_kinematic", [])
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_c", "y_c", "cp", "p_kinematic_m2_s2"])
        for x, y, cp, p in zip(xs, ys, cps, ps):
            writer.writerow([x, y, cp, p])
    return out_path


def export_experiment_vtk(sim_result: dict[str, Any], out_path: Path) -> Path:
    """Export 2D structured grid prediction fields in ParaView-compatible legacy VTK format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fg = sim_result.get("field_grid", {})
    nx = int(fg.get("nx", 0))
    ny = int(fg.get("ny", 0))
    xs = fg.get("xs", [])
    ys = fg.get("ys", [])
    ux = fg.get("ux", [])
    uy = fg.get("uy", [])
    p = fg.get("p_kinematic", [])
    nut = fg.get("nut", [])
    vort = fg.get("vorticity", [])

    lines = [
        "# vtk DataFile Version 3.0",
        "AeroTwin 2D Aerodynamic Surrogate Prediction Field",
        "ASCII",
        "DATASET STRUCTURED_GRID",
        f"DIMENSIONS {nx} {ny} 1",
        f"POINTS {nx * ny} float",
    ]
    for y in ys:
        for x in xs:
            lines.append(f"{x:.6f} {y:.6f} 0.0")
    lines.append(f"POINT_DATA {nx * ny}")
    lines.append("VECTORS velocity float")
    for u_val, v_val in zip(ux, uy):
        lines.append(f"{u_val:.6f} {v_val:.6f} 0.0")
    for scalar_name, arr in [("p_kinematic", p), ("nut", nut), ("vorticity", vort)]:
        lines.append(f"SCALARS {scalar_name} float 1")
        lines.append("LOOKUP_TABLE default")
        for val in arr:
            lines.append(f"{val:.6f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_experiment_pdf(
    experiment_id: int,
    title: str,
    sim_result: dict[str, Any],
    hardware_info: dict[str, Any],
    out_path: Path,
) -> Path:
    """Generate a real factual PDF report for an experiment using ReportLab."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(f"<b>AeroTwin Scientific Experiment Report #{experiment_id}</b>", styles["Title"]))
    story.append(Paragraph(f"Title: {title}", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Generated UTC: {datetime.now(timezone.utc).isoformat()} | Model: {sim_result.get('model_name', 'N/A')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    oc = sim_result.get("operating_conditions", {})
    aero = sim_result.get("aerodynamics", {})
    phys = sim_result.get("physics_consistency", {})
    af = sim_result.get("airfoil", {})

    rows = [
        ["Parameter", "Value"],
        ["Airfoil Geometry", f"{af.get('id', 'N/A')} ({af.get('name', '')})"],
        ["Angle of Attack (deg)", str(oc.get("alpha_deg", "N/A"))],
        ["Reynolds Number", f"{oc.get('reynolds', 0):.3e}"],
        ["Freestream Velocity (m/s)", str(oc.get("u_inf", "N/A"))],
        ["Chord Length (m)", str(oc.get("chord", 1.0))],
        ["Predicted Lift Coefficient (Cl)", str(aero.get("cl_pressure_integrated", "N/A"))],
        ["Predicted Pressure Drag (Cd_p only)", str(aero.get("cd_pressure_only", "N/A"))],
        ["Continuity Residual RMS (1/s)", str(phys.get("continuity_rms_s_inv", "N/A"))],
        ["Momentum Residual RMS (m/s^2)", str(phys.get("momentum_rms_m_s2", "N/A"))],
        ["Inference Latency (ms)", str(sim_result.get("inference_ms", "N/A"))],
        ["Out-of-Distribution Flag", str(sim_result.get("out_of_distribution", False))],
    ]
    tbl = Table(rows, colWidths=[220, 300])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 14))

    story.append(Paragraph("<b>Physical Dimensionality & Limitations</b>", styles["Heading3"]))
    story.append(Paragraph(phys.get("physical_dimensionality", ""), styles["Normal"]))
    story.append(Paragraph(aero.get("note_viscous_drag", ""), styles["Normal"]))
    for w in sim_result.get("warnings", []):
        story.append(Paragraph(f"- Warning: {w}", styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Hardware & Provenance</b>", styles["Heading3"]))
    gpu_str = ", ".join(g["name"] for g in hardware_info.get("gpus", [])) or "CPU"
    story.append(
        Paragraph(
            f"Host OS: {hardware_info.get('os', 'unknown')} | GPU: {gpu_str} | "
            f"PyTorch: {hardware_info.get('torch_version', 'unknown')}",
            styles["Normal"],
        )
    )
    doc.build(story)
    return out_path
