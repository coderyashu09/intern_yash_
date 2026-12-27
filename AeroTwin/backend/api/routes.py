"""Versioned /api/v1 REST endpoints for AeroTwin."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from backend.api.schemas import (
    ExperimentCreateRequest,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    ReportCreateRequest,
    RoleUpdateRequest,
    SimulationRequest,
    SystemSettingUpdate,
    TrainingStartRequest,
)
from backend.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_user,
    get_user_roles,
    hash_password,
    require_roles,
    safe_resolve_under,
    validate_safe_identifier,
    verify_password,
)
from backend.database.models import (
    AirfoilGeometryRecord,
    AuditLog,
    Dataset,
    DatasetSplit,
    Experiment,
    ModelArtifact,
    ModelVersion,
    Report,
    SimulationJob,
    SimulationResult,
    SystemSetting,
    TrainingJob,
    TrainingMetric,
    User,
    UserRole,
)
from backend.database.seed import ensure_roles, sync_datasets_and_models_from_disk
from backend.database.session import get_db
from backend.services.reporting import (
    export_experiment_csv,
    export_experiment_json,
    export_experiment_pdf,
    export_experiment_vtk,
)
from ml.data.audit import run_audit
from ml.data.parsers import load_ghia_cavity_data, load_uiuc_airfoil, parse_uiuc_dat_text
from ml.evaluation.nasa_validation import run_nasa_naca0012_validation
from ml.inference.predictor import (
    predict_burgers_field,
    predict_cylinder_snapshot,
    run_airfoil_prediction,
)
from ml.preprocessing.geometry import compute_outward_normals
from ml.utils.config import inspect_hardware, load_config

router = APIRouter(prefix="/api/v1")


def _audit(db: Session, user_id: int | None, action: str, resource: str, details: dict[str, Any] | None = None, ip: str = "") -> None:
    db.add(
        AuditLog(
            user_id=user_id,
            action=action,
            resource=resource,
            details_json=json.dumps(details or {}),
            ip_address=ip,
        )
    )


# ---------------------------------------------------------------------------
# Health & System
# ---------------------------------------------------------------------------
@router.get("/health", tags=["health"])
def health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    datasets_cnt = db.query(Dataset).count()
    models_ready = db.query(ModelVersion).filter(ModelVersion.status == "ready").count()
    return {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_registered": datasets_cnt,
        "models_ready": models_ready,
    }


@router.get("/system/telemetry", tags=["system"])
def system_telemetry(db: Session = Depends(get_db)) -> dict[str, Any]:
    hw = inspect_hardware()
    models = db.query(ModelVersion).all()
    running_jobs = db.query(TrainingJob).filter(TrainingJob.status.in_(["queued", "running", "resuming"])).count()
    completed_experiments = db.query(Experiment).count()
    completed_simulations = db.query(SimulationJob).count()
    reports_count = db.query(Report).count()
    datasets_count = db.query(Dataset).count()
    validated_datasets = db.query(Dataset).filter(Dataset.integrity_verified.is_(True)).count()
    return {
        "hardware": hw,
        "counts": {
            "datasets": datasets_count,
            "validated_datasets": validated_datasets,
            "models_total": len(models),
            "models_ready": sum(1 for m in models if m.status == "ready"),
            "running_training_jobs": running_jobs,
            "completed_experiments": completed_experiments,
            "completed_simulations": completed_simulations,
            "reports": reports_count,
        },
    }


# ---------------------------------------------------------------------------
# Auth & Users
# ---------------------------------------------------------------------------
@router.post("/auth/register", tags=["auth"])
def register(req: RegisterRequest, request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    reg_setting = db.query(SystemSetting).filter(SystemSetting.key == "registration_enabled").first()
    if reg_setting and reg_setting.value.lower() != "true":
        raise HTTPException(status_code=403, detail="Public registration is disabled by administrator")

    if db.query(User).filter((User.username == req.username) | (User.email == req.email)).first():
        raise HTTPException(status_code=409, detail="Username or email already exists")

    roles = ensure_roles(db)
    user = User(
        username=req.username,
        email=req.email,
        full_name=req.full_name,
        password_hash=hash_password(req.password),
        is_active=True,
    )
    db.add(user)
    db.flush()
    db.add(UserRole(user_id=user.id, role_id=roles["researcher"].id))
    _audit(db, user.id, "user_registered", f"user:{user.username}", ip=request.client.host if request.client else "")
    db.commit()
    return {"id": user.id, "username": user.username, "roles": ["researcher"]}


@router.post("/auth/login", tags=["auth"])
def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
    user = db.query(User).filter(User.username == req.username).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is deactivated")

    roles = get_user_roles(db, user.id)
    access = create_access_token(user.id, user.username, roles)
    refresh = create_refresh_token(user.id)
    response.set_cookie("aerotwin_access_token", access, httponly=True, samesite="lax", max_age=3600)
    _audit(db, user.id, "login_success", f"user:{user.username}", ip=request.client.host if request.client else "")
    db.commit()
    return {
        "access_token": access,
        "refresh_token": refresh,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "full_name": user.full_name,
            "roles": roles,
        },
    }


@router.post("/auth/refresh", tags=["auth"])
def refresh_token(req: RefreshRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    payload = decode_token(req.refresh_token)
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    user = db.query(User).filter(User.id == int(payload["sub"])).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User inactive")
    roles = get_user_roles(db, user.id)
    return {"access_token": create_access_token(user.id, user.username, roles), "token_type": "bearer"}


@router.post("/auth/logout", tags=["auth"])
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie("aerotwin_access_token")
    return {"status": "logged_out"}


@router.get("/auth/me", tags=["auth"])
def get_me(user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "is_active": user.is_active,
        "roles": getattr(user, "_cached_roles", []),
    }


@router.put("/users/me/profile", tags=["users"])
def update_my_profile(
    full_name: str = Query(..., max_length=128),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    user.full_name = full_name
    db.commit()
    return {"id": user.id, "full_name": user.full_name}


# ---------------------------------------------------------------------------
# Datasets & EDA
# ---------------------------------------------------------------------------
@router.get("/datasets", tags=["datasets"])
def list_datasets(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(Dataset).order_by(Dataset.id.asc()).all()
    splits = db.query(DatasetSplit).all()
    return {
        "datasets": [
            {
                "id": d.id,
                "slug": d.slug,
                "name": d.name,
                "category": d.category,
                "license": d.license,
                "source_url": d.source_url,
                "record_count": d.record_count,
                "integrity_verified": d.integrity_verified,
                "metadata": json.loads(d.metadata_json),
            }
            for d in rows
        ],
        "splits": [
            {
                "split_name": s.split_name,
                "seed": s.seed,
                "train_count": s.train_count,
                "val_count": s.val_count,
                "test_count": s.test_count,
            }
            for s in splits
        ],
    }


@router.get("/datasets/eda-summary", tags=["datasets"])
def get_eda_summary() -> dict[str, Any]:
    cfg = load_config()
    p = Path(cfg["paths"]["metadata_dir"]) / "eda_summary.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="EDA summary not generated yet")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Airfoils (UIUC 1,684 + Custom Upload)
# ---------------------------------------------------------------------------
@router.get("/airfoils", tags=["airfoils"])
def search_airfoils(
    q: str = Query(default="", max_length=64),
    min_thickness: float = Query(default=0.0, ge=0.0, le=1.0),
    max_thickness: float = Query(default=1.0, ge=0.0, le=1.0),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(AirfoilGeometryRecord).filter(
        AirfoilGeometryRecord.max_thickness_ratio >= min_thickness,
        AirfoilGeometryRecord.max_thickness_ratio <= max_thickness,
    )
    if q.strip():
        like = f"%{q.strip()}%"
        query = query.filter(
            (AirfoilGeometryRecord.airfoil_id.ilike(like)) | (AirfoilGeometryRecord.name.ilike(like))
        )
    total = query.count()
    items = query.order_by(AirfoilGeometryRecord.airfoil_id.asc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "items": [
            {
                "airfoil_id": a.airfoil_id,
                "name": a.name,
                "source": a.source,
                "format": a.format_detected,
                "n_points": a.n_points,
                "max_thickness_ratio": a.max_thickness_ratio,
                "max_camber_ratio": a.max_camber_ratio,
            }
            for a in items
        ],
    }


@router.get("/airfoils/{airfoil_id}", tags=["airfoils"])
def get_airfoil_geometry(airfoil_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    validate_safe_identifier(airfoil_id, "airfoil_id")
    rec = db.query(AirfoilGeometryRecord).filter(AirfoilGeometryRecord.airfoil_id == airfoil_id).first()
    try:
        if rec and rec.source == "custom" and rec.file_ref:
            geom = parse_uiuc_dat_text(Path(rec.file_ref).read_text(encoding="utf-8"), airfoil_id=airfoil_id)
        else:
            geom = load_uiuc_airfoil(airfoil_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Airfoil '{airfoil_id}' not found") from exc

    normals = compute_outward_normals(geom.points)
    return {
        "airfoil_id": geom.id,
        "name": geom.name,
        "format_detected": geom.format_detected,
        "n_points": geom.n_points,
        "chord": geom.chord,
        "max_thickness_ratio": round(geom.max_thickness_ratio, 5),
        "max_thickness_x": round(geom.max_thickness_x, 4),
        "max_camber_ratio": round(geom.max_camber_ratio, 5),
        "max_camber_x": round(geom.max_camber_x, 4),
        "trailing_edge_gap": round(geom.trailing_edge_gap, 6),
        "points": geom.points.tolist(),
        "upper_surface": geom.upper_surface.tolist(),
        "lower_surface": geom.lower_surface.tolist(),
        "normals_out": normals.tolist(),
    }


@router.post("/airfoils/upload", tags=["airfoils"])
async def upload_custom_airfoil(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".dat"):
        raise HTTPException(status_code=400, detail="Only .dat coordinate files are permitted")
    raw = await file.read()
    if len(raw) > 512 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded .dat file exceeds 512 KB limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="File must be valid UTF-8 text") from exc

    stem = Path(file.filename).stem
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:48] or "custom"
    custom_id = f"custom_{safe_stem}_{uuid.uuid4().hex[:6]}"
    try:
        geom = parse_uiuc_dat_text(text, airfoil_id=custom_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cfg = load_config()
    custom_dir = Path(cfg["paths"]["app_root"]) / "data" / "custom_airfoils"
    custom_dir.mkdir(parents=True, exist_ok=True)
    target = safe_resolve_under(custom_dir, f"{custom_id}.dat")
    target.write_text(text, encoding="utf-8")

    rec = AirfoilGeometryRecord(
        airfoil_id=custom_id,
        name=geom.name[:128],
        source="custom",
        format_detected=geom.format_detected,
        n_points=geom.n_points,
        max_thickness_ratio=geom.max_thickness_ratio,
        max_camber_ratio=geom.max_camber_ratio,
        file_ref=str(target),
        owner_id=user.id,
    )
    db.add(rec)
    _audit(db, user.id, "airfoil_uploaded", f"airfoil:{custom_id}")
    db.commit()
    return {"airfoil_id": custom_id, "name": geom.name, "n_points": geom.n_points, "points": geom.points.tolist()}


# ---------------------------------------------------------------------------
# Models Registry
# ---------------------------------------------------------------------------
@router.get("/models", tags=["models"])
def list_models(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(ModelVersion).order_by(ModelVersion.module_name.asc(), ModelVersion.id.asc()).all()
    out = []
    for m in rows:
        art = db.query(ModelArtifact).filter(ModelArtifact.model_version_id == m.id).first()
        file_exists = bool(art and Path(art.file_path).is_file())
        out.append(
            {
                "id": m.id,
                "model_name": m.model_name,
                "version": m.version,
                "module_name": m.module_name,
                "architecture": m.architecture,
                "status": "ready" if (m.status == "ready" and file_exists) else "not_ready",
                "is_active_production": m.is_active_production,
                "metrics": json.loads(m.metrics_json or "{}"),
                "artifact_size_bytes": art.size_bytes if art else 0,
                "artifact_sha256": art.sha256 if art else "",
            }
        )
    return {"models": out}


@router.post("/models/{model_id}/promote", tags=["models"])
def promote_model(
    model_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    mv = db.query(ModelVersion).filter(ModelVersion.id == model_id).first()
    if not mv:
        raise HTTPException(status_code=404, detail="Model not found")
    # Demote siblings in same module
    db.query(ModelVersion).filter(ModelVersion.module_name == mv.module_name).update({"is_active_production": False})
    mv.is_active_production = True
    _audit(db, admin.id, "model_promoted", f"model:{mv.model_name}:{mv.version}")
    db.commit()
    return {"status": "promoted", "model_name": mv.model_name, "version": mv.version}


# ---------------------------------------------------------------------------
# Simulations & Real Inference
# ---------------------------------------------------------------------------
@router.post("/simulations/airfoil", tags=["simulations"])
def run_airfoil_simulation(
    req: SimulationRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    validate_safe_identifier(req.airfoil_id, "airfoil_id")
    validate_safe_identifier(req.model_name, "model_name")

    mv = db.query(ModelVersion).filter(ModelVersion.model_name == req.model_name).first()
    if not mv or mv.status != "ready":
        raise HTTPException(status_code=503, detail=f"Model '{req.model_name}' is not ready for inference.")

    custom_text = req.custom_dat_text
    if not custom_text:
        rec = db.query(AirfoilGeometryRecord).filter(AirfoilGeometryRecord.airfoil_id == req.airfoil_id).first()
        if rec and rec.source == "custom" and rec.file_ref and Path(rec.file_ref).is_file():
            custom_text = Path(rec.file_ref).read_text(encoding="utf-8")

    try:
        result = run_airfoil_prediction(
            airfoil_id=req.airfoil_id,
            alpha_deg=req.alpha_deg,
            reynolds=req.reynolds,
            u_inf=req.u_inf,
            chord=req.chord,
            nu=req.nu,
            rho=req.rho,
            model_name=req.model_name,
            nx=req.nx,
            ny=req.ny,
            custom_dat_text=custom_text,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    cfg = load_config()
    pred_dir = Path(cfg["paths"]["artifacts_dir"]) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sim_uid = uuid.uuid4().hex[:12]
    pred_file = pred_dir / f"sim_{sim_uid}.json"
    pred_file.write_text(json.dumps(result), encoding="utf-8")

    job = SimulationJob(
        owner_id=user.id,
        airfoil_id=req.airfoil_id,
        model_name=req.model_name,
        status="completed",
        params_json=req.model_dump_json(),
        inference_ms=result["inference_ms"],
    )
    db.add(job)
    db.flush()

    db.add(
        SimulationResult(
            simulation_job_id=job.id,
            cl_pred=result["aerodynamics"]["cl_pressure_integrated"],
            cd_p_pred=result["aerodynamics"]["cd_pressure_only"],
            out_of_distribution=result["out_of_distribution"],
            result_file_ref=str(pred_file),
        )
    )
    db.commit()
    return {"simulation_job_id": job.id, **result}


@router.get("/simulations/burgers", tags=["simulations"])
def get_burgers_prediction(model_name: str = Query(default="burgers_pinn")) -> dict[str, Any]:
    validate_safe_identifier(model_name, "model_name")
    try:
        return predict_burgers_field(model_name=model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/simulations/cylinder", tags=["simulations"])
def get_cylinder_prediction(
    t_index: int = Query(default=100, ge=0, le=199),
    model_name: str = Query(default="cylinder_pinn"),
) -> dict[str, Any]:
    validate_safe_identifier(model_name, "model_name")
    try:
        return predict_cylinder_snapshot(t_index=t_index, model_name=model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Experiments & Reports
# ---------------------------------------------------------------------------
@router.get("/experiments", tags=["experiments"])
def list_experiments(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    roles = getattr(user, "_cached_roles", [])
    q = db.query(Experiment)
    if "admin" not in roles:
        q = q.filter((Experiment.owner_id == user.id) | (Experiment.owner_id.is_(None)))
    rows = q.order_by(Experiment.created_at.desc()).limit(100).all()
    return {
        "experiments": [
            {
                "id": e.id,
                "title": e.title,
                "module_name": e.module_name,
                "airfoil_id": e.airfoil_id,
                "model_name": e.model_name,
                "params": json.loads(e.params_json or "{}"),
                "summary": json.loads(e.summary_json or "{}"),
                "created_at": e.created_at.isoformat(),
            }
            for e in rows
        ]
    }


@router.post("/experiments", tags=["experiments"])
def create_experiment(
    req: ExperimentCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exp = Experiment(
        title=req.title,
        module_name=req.module_name,
        airfoil_id=req.airfoil_id,
        model_name=req.model_name,
        params_json=json.dumps(req.params),
        summary_json=json.dumps(req.summary),
        owner_id=user.id,
    )
    db.add(exp)
    db.flush()
    if req.simulation_job_id:
        sj = db.query(SimulationJob).filter(SimulationJob.id == req.simulation_job_id).first()
        if sj:
            sj.experiment_id = exp.id
    _audit(db, user.id, "experiment_saved", f"experiment:{exp.id}")
    db.commit()
    return {"id": exp.id, "title": exp.title, "created_at": exp.created_at.isoformat()}


@router.get("/reports", tags=["reports"])
def list_reports(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(Report).order_by(Report.created_at.desc()).limit(100).all()
    return {
        "reports": [
            {
                "id": r.id,
                "experiment_id": r.experiment_id,
                "title": r.title,
                "format": r.format,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@router.post("/reports", tags=["reports"])
def generate_report(
    req: ReportCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    exp = db.query(Experiment).filter(Experiment.id == req.experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    # Find linked SimulationResult if available
    sj = db.query(SimulationJob).filter(SimulationJob.experiment_id == exp.id).order_by(SimulationJob.id.desc()).first()
    sim_result: dict[str, Any]
    if sj:
        sr = db.query(SimulationResult).filter(SimulationResult.simulation_job_id == sj.id).first()
        if sr and Path(sr.result_file_ref).is_file():
            sim_result = json.loads(Path(sr.result_file_ref).read_text(encoding="utf-8"))
        else:
            sim_result = {"model_name": exp.model_name, "operating_conditions": json.loads(exp.params_json), "aerodynamics": json.loads(exp.summary_json)}
    else:
        sim_result = {"model_name": exp.model_name, "operating_conditions": json.loads(exp.params_json), "aerodynamics": json.loads(exp.summary_json)}

    cfg = load_config()
    rep_dir = Path(cfg["paths"]["app_root"]) / "reports" / "generated"
    rep_dir.mkdir(parents=True, exist_ok=True)
    title = req.title or f"AeroTwin Experiment #{exp.id} - {exp.title}"
    out_file = rep_dir / f"report_exp_{exp.id}_{uuid.uuid4().hex[:6]}.{req.format}"

    if req.format == "json":
        export_experiment_json({"experiment_id": exp.id, "title": title, "result": sim_result}, out_file)
    elif req.format == "csv":
        export_experiment_csv(sim_result, out_file)
    elif req.format == "vtk":
        export_experiment_vtk(sim_result, out_file)
    else:
        export_experiment_pdf(exp.id, title, sim_result, inspect_hardware(), out_file)

    rep = Report(
        experiment_id=exp.id,
        title=title[:160],
        format=req.format,
        file_path=str(out_file),
        owner_id=user.id,
    )
    db.add(rep)
    _audit(db, user.id, "report_generated", f"report:{out_file.name}")
    db.commit()
    return {"id": rep.id, "title": rep.title, "format": rep.format, "download_url": f"/api/v1/reports/{rep.id}/download"}


@router.get("/reports/{report_id}/download", tags=["reports"])
def download_report(
    report_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    rep = db.query(Report).filter(Report.id == report_id).first()
    if not rep or not Path(rep.file_path).is_file():
        raise HTTPException(status_code=404, detail="Report file not found")
    return FileResponse(path=rep.file_path, filename=Path(rep.file_path).name)


# ---------------------------------------------------------------------------
# Evaluation & Validation (Actual Computed Metrics & Plots)
# ---------------------------------------------------------------------------
@router.get("/evaluation/summary", tags=["evaluation"])
def get_evaluation_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    cfg = load_config()
    metrics_dir = Path(cfg["paths"]["artifacts_dir"]) / "metrics"
    out: dict[str, Any] = {}
    for key, fname in [
        ("burgers", "burgers_metrics.json"),
        ("cylinder", "cylinder_metrics.json"),
        ("cavity", "cavity_metrics.json"),
        ("airfrans", "airfrans_comparison.json"),
        ("extrapolation", "extrapolation_metrics.json"),
    ]:
        fp = metrics_dir / fname
        if fp.is_file():
            out[key] = json.loads(fp.read_text(encoding="utf-8"))
        else:
            out[key] = {"status": "not_ready"}
    return out


@router.get("/evaluation/plots/{plot_name}", tags=["evaluation"])
def get_evaluation_plot(plot_name: str) -> FileResponse:
    validate_safe_identifier(plot_name, "plot_name")
    cfg = load_config()
    plots_dir = Path(cfg["paths"]["artifacts_dir"]) / "plots"
    target = safe_resolve_under(plots_dir, plot_name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(path=str(target), media_type="image/png")


@router.get("/validation/nasa", tags=["validation"])
def get_nasa_validation() -> dict[str, Any]:
    cfg = load_config()
    fp = Path(cfg["paths"]["artifacts_dir"]) / "metrics" / "nasa_validation.json"
    if not fp.is_file():
        try:
            return run_nasa_naca0012_validation()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return json.loads(fp.read_text(encoding="utf-8"))


@router.get("/validation/ghia-cavity", tags=["validation"])
def get_ghia_cavity_validation() -> dict[str, Any]:
    cfg = load_config()
    fp = Path(cfg["paths"]["artifacts_dir"]) / "metrics" / "cavity_metrics.json"
    benchmark = load_ghia_cavity_data()
    cavity_eval = json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else {"status": "not_ready"}
    return {"benchmark": benchmark, "pinn_evaluation": cavity_eval}


# ---------------------------------------------------------------------------
# Training Management & Admin
# ---------------------------------------------------------------------------
@router.get("/training/jobs", tags=["training"])
def list_training_jobs(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    jobs = db.query(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(50).all()
    return {
        "jobs": [
            {
                "id": j.id,
                "module_name": j.module_name,
                "model_tag": j.model_tag,
                "status": j.status,
                "progress_pct": j.progress_pct,
                "current_epoch": j.current_epoch,
                "total_epochs": j.total_epochs,
                "checkpoint_path": j.checkpoint_path,
                "error_message": j.error_message,
                "created_at": j.created_at.isoformat(),
            }
            for j in jobs
        ]
    }


@router.post("/training/jobs", tags=["training"])
def queue_training_job(
    req: TrainingStartRequest,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    job = TrainingJob(
        module_name=req.module_name,
        model_tag=req.model_tag,
        status="queued",
        config_json=req.model_dump_json(),
        total_epochs=req.epochs,
        created_by=admin.id,
    )
    db.add(job)
    _audit(db, admin.id, "training_queued", f"training:{req.module_name}:{req.model_tag}")
    db.commit()
    return {"id": job.id, "status": job.status, "module_name": job.module_name, "model_tag": job.model_tag}


@router.post("/training/jobs/{job_id}/cancel", tags=["training"])
def cancel_training_job(
    job_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
    _audit(db, admin.id, "training_cancel_requested", f"training_job:{job_id}")
    db.commit()
    return {"id": job.id, "status": job.status, "cancel_requested": True}


@router.post("/training/jobs/{job_id}/resume", tags=["training"])
def resume_training_job(
    job_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    cfg = json.loads(job.config_json or "{}")
    if job.checkpoint_path:
        cfg["resume_checkpoint"] = job.checkpoint_path
    new_job = TrainingJob(
        module_name=job.module_name,
        model_tag=job.model_tag,
        status="resuming",
        config_json=json.dumps(cfg),
        total_epochs=job.total_epochs,
        created_by=admin.id,
    )
    db.add(new_job)
    _audit(db, admin.id, "training_resumed", f"training_job:{job_id}")
    db.commit()
    return {"id": new_job.id, "status": new_job.status}


@router.get("/training/jobs/{job_id}/metrics", tags=["training"])
def get_training_metrics(job_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(TrainingMetric)
        .filter(TrainingMetric.training_job_id == job_id)
        .order_by(TrainingMetric.epoch.asc())
        .all()
    )
    return {"metrics": [json.loads(r.metrics_json) for r in rows]}


@router.get("/training/jobs/{job_id}/stream", tags=["training"])
async def stream_training_progress(job_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    async def event_gen():
        last_epoch = -1
        for _ in range(180):
            db.expire_all()
            job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
            if not job:
                yield f"data: {json.dumps({'error': 'not_found'})}\n\n"
                break
            latest = (
                db.query(TrainingMetric)
                .filter(TrainingMetric.training_job_id == job_id, TrainingMetric.epoch > last_epoch)
                .order_by(TrainingMetric.epoch.asc())
                .all()
            )
            for m in latest:
                last_epoch = m.epoch
                yield f"data: {json.dumps({'status': job.status, 'progress_pct': job.progress_pct, 'metric': json.loads(m.metrics_json)})}\n\n"
            if job.status in {"completed", "failed", "cancelled"}:
                yield f"data: {json.dumps({'status': job.status, 'progress_pct': job.progress_pct, 'done': True})}\n\n"
                break
            await asyncio.sleep(1.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Admin Endpoints
# ---------------------------------------------------------------------------
@router.get("/admin/users", tags=["admin"])
def admin_list_users(
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    users = db.query(User).order_by(User.id.asc()).all()
    return {
        "users": [
            {
                "id": u.id,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "is_active": u.is_active,
                "roles": get_user_roles(db, u.id),
                "created_at": u.created_at.isoformat(),
            }
            for u in users
        ]
    }


@router.post("/admin/users/{user_id}/toggle-active", tags=["admin"])
def admin_toggle_user(
    user_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot deactivate yourself")
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    u.is_active = not u.is_active
    _audit(db, admin.id, "user_toggled", f"user:{u.username}", {"is_active": u.is_active})
    db.commit()
    return {"id": u.id, "is_active": u.is_active}


@router.put("/admin/users/{user_id}/roles", tags=["admin"])
def admin_set_roles(
    user_id: int,
    req: RoleUpdateRequest,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    roles_map = ensure_roles(db)
    db.query(UserRole).filter(UserRole.user_id == user_id).delete()
    for r_name in req.roles:
        db.add(UserRole(user_id=user_id, role_id=roles_map[r_name].id))
    _audit(db, admin.id, "roles_updated", f"user:{u.username}", {"roles": req.roles})
    db.commit()
    return {"id": u.id, "roles": req.roles}


@router.get("/admin/audit-logs", tags=["admin"])
def admin_audit_logs(
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(200).all()
    return {
        "logs": [
            {
                "id": a.id,
                "user_id": a.user_id,
                "action": a.action,
                "resource": a.resource,
                "details": json.loads(a.details_json or "{}"),
                "ip_address": a.ip_address,
                "created_at": a.created_at.isoformat(),
            }
            for a in rows
        ]
    }


@router.post("/admin/datasets/verify", tags=["admin"])
def admin_verify_datasets(
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    audit = run_audit()
    sync_datasets_and_models_from_disk(db)
    _audit(db, admin.id, "dataset_integrity_verified", "all_datasets")
    db.commit()
    return {"status": "verified", "airfrans_complete": audit["airfrans"]["verified_complete_cases"]}


@router.get("/admin/settings", tags=["admin"])
def admin_get_settings(
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(SystemSetting).all()
    return {"settings": {r.key: r.value for r in rows}}


@router.put("/admin/settings", tags=["admin"])
def admin_update_setting(
    req: SystemSettingUpdate,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    s = db.query(SystemSetting).filter(SystemSetting.key == req.key).first()
    if not s:
        s = SystemSetting(key=req.key, value=req.value)
        db.add(s)
    else:
        s.value = req.value
    _audit(db, admin.id, "setting_updated", f"setting:{req.key}", {"value": req.value})
    db.commit()
    return {"key": s.key, "value": s.value}


@router.post("/admin/backup", tags=["admin"])
def admin_backup_db(admin: User = Depends(require_roles("admin")), db: Session = Depends(get_db)) -> dict[str, Any]:
    cfg = load_config()
    db_file = Path(cfg["paths"]["app_root"]) / "data" / "aerotwin.db"
    backup_dir = Path(cfg["paths"]["app_root"]) / "data" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = backup_dir / f"aerotwin_backup_{ts}.db"
    if db_file.is_file():
        shutil.copy2(db_file, dest)
    _audit(db, admin.id, "database_backup", dest.name)
    db.commit()
    return {"backup_file": dest.name, "size_bytes": dest.stat().st_size if dest.is_file() else 0}
