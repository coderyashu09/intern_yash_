"""Database seeding from verified dataset metadata & secure first-admin initialization."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from sqlalchemy.orm import Session

from backend.core.security import hash_password
from backend.database.models import (
    AirfoilGeometryRecord,
    AuditLog,
    Dataset,
    DatasetSplit,
    EvaluationRun,
    ModelArtifact,
    ModelVersion,
    Role,
    SystemSetting,
    User,
    UserRole,
    ValidationResult,
)
from backend.database.session import SessionLocal, init_db
from ml.data.audit import sha256_file
from ml.utils.config import load_config


def ensure_roles(db: Session) -> dict[str, Role]:
    role_defs = {
        "admin": "Full system, user, training, and model registry administration",
        "researcher": "Run simulations, manage experiments, view datasets and validations",
        "viewer": "Read-only access to dashboards, datasets, and published reports",
    }
    out: dict[str, Role] = {}
    for name, desc in role_defs.items():
        r = db.query(Role).filter(Role.name == name).first()
        if not r:
            r = Role(name=name, description=desc)
            db.add(r)
            db.flush()
        out[name] = r
    return out


def sync_datasets_and_models_from_disk(db: Session) -> None:
    """Populate dataset registry, UIUC index, model versions, and evaluations from real local files."""
    cfg = load_config()
    meta_dir = Path(cfg["paths"]["metadata_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])

    audit_file = meta_dir / "audit_report.json"
    if audit_file.is_file():
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        dataset_specs = [
            (
                "airfrans",
                "AirfRANS Steady 2D Airfoil RANS",
                "cfd_simulation",
                "ODbL-1.0",
                "https://airfrans.readthedocs.io/en/latest/notes/dataset.html",
                audit["airfrans"]["verified_complete_cases"],
                audit["airfrans"]["verified_complete_cases"] == 1000,
                audit["airfrans"],
            ),
            (
                "burgers_shock",
                "1D Viscous Burgers Shock Benchmark",
                "analytical_pinn_benchmark",
                "MIT (Raissi et al.)",
                "https://github.com/maziarraissi/PINNs",
                256 * 100,
                True,
                audit["pinn_benchmarks"]["burgers_shock"],
            ),
            (
                "cylinder_wake",
                "2D Unsteady Cylinder Wake (Re=100)",
                "cfd_pinn_benchmark",
                "MIT (Raissi et al.)",
                "https://github.com/maziarraissi/PINNs",
                5000 * 200,
                True,
                audit["pinn_benchmarks"]["cylinder_nektar_wake"],
            ),
            (
                "nasa_naca0012",
                "NASA TMR NACA 0012 Validation",
                "experimental_and_cfd_validation",
                "NASA Public Domain",
                "https://tmbwg.github.io/turbmodels/naca0012_val.html",
                audit["nasa_naca0012"]["file_count"],
                True,
                audit["nasa_naca0012"],
            ),
            (
                "uiuc_airfoils",
                "UIUC Airfoil Coordinates Database",
                "geometry",
                "UIUC Public Archive",
                "https://m-selig.ae.illinois.edu/ads/coord_database.html",
                audit["uiuc_airfoils"]["file_count"],
                True,
                audit["uiuc_airfoils"],
            ),
            (
                "ghia_cavity",
                "Ghia et al. (1982) Lid-Driven Cavity",
                "numerical_benchmark",
                "Academic Reference",
                "https://doi.org/10.1016/0021-9991(82)90058-4",
                5,
                True,
                audit["ghia_cavity"],
            ),
        ]
        for slug, name, cat, lic, url, cnt, verified, meta in dataset_specs:
            ds = db.query(Dataset).filter(Dataset.slug == slug).first()
            if not ds:
                ds = Dataset(
                    slug=slug,
                    name=name,
                    category=cat,
                    license=lic,
                    source_url=url,
                    record_count=cnt,
                    integrity_verified=verified,
                    metadata_json=json.dumps(meta),
                )
                db.add(ds)
                db.flush()
            else:
                ds.record_count = cnt
                ds.integrity_verified = verified
                ds.metadata_json = json.dumps(meta)

        # Splits
        splits_file = splits_dir / "airfrans_splits.json"
        af_ds = db.query(Dataset).filter(Dataset.slug == "airfrans").first()
        if splits_file.is_file() and af_ds:
            sp_data = json.loads(splits_file.read_text(encoding="utf-8"))
            for sp_name in ["full", "scarce", "reynolds", "aoa"]:
                if sp_name in sp_data:
                    existing_sp = (
                        db.query(DatasetSplit)
                        .filter(DatasetSplit.dataset_id == af_ds.id, DatasetSplit.split_name == sp_name)
                        .first()
                    )
                    if not existing_sp:
                        db.add(
                            DatasetSplit(
                                dataset_id=af_ds.id,
                                split_name=sp_name,
                                seed=int(sp_data.get("seed", 42)),
                                train_count=len(sp_data[sp_name]["train"]),
                                val_count=len(sp_data[sp_name]["val"]),
                                test_count=len(sp_data[sp_name]["test"]),
                                file_ref=str(splits_file),
                            )
                        )

    # UIUC airfoils metadata
    uiuc_index = meta_dir / "uiuc_index.json"
    if uiuc_index.is_file() and db.query(AirfoilGeometryRecord).count() == 0:
        data = json.loads(uiuc_index.read_text(encoding="utf-8"))
        uiuc_dir = Path(cfg["paths"]["uiuc_dir"])
        objs = []
        for item in data.get("airfoils", []):
            objs.append(
                AirfoilGeometryRecord(
                    airfoil_id=item["id"],
                    name=item["name"][:128],
                    source="uiuc",
                    format_detected=item["format"],
                    n_points=int(item["n_points"]),
                    max_thickness_ratio=float(item["max_thickness_ratio"]),
                    max_camber_ratio=float(item["max_camber_ratio"]),
                    file_ref=str(uiuc_dir / f"{item['id']}.dat"),
                )
            )
        db.bulk_save_objects(objs)

    # Sync trained model checkpoints from artifacts/models
    models_dir = artifacts_dir / "models"
    if models_dir.is_dir():
        import torch

        model_catalog = {
            "burgers_baseline": ("burgers_1d", "PINNMLP (Supervised)"),
            "burgers_pinn": ("burgers_1d", "PINNMLP (Burgers PDE)"),
            "cylinder_baseline": ("cylinder_wake_2d", "PINNMLP (Supervised)"),
            "cylinder_pinn": ("cylinder_wake_2d", "PINNMLP (2D Unsteady NS)"),
            "cavity_pinn_re100": ("lid_driven_cavity_2d", "PINNMLP (Steady NS Re=100)"),
            "cavity_pinn_re1000": ("lid_driven_cavity_2d", "PINNMLP (Steady NS Re=1000)"),
            "airfrans_mlp_baseline": ("airfrans_2d", "AirfRANSSurrogateNet (MLP)"),
            "airfrans_rans_pinn": ("airfrans_2d", "AirfRANSSurrogateNet (Fourier-ResNet + Steady RANS)"),
        }
        for model_name, (mod_name, arch_label) in model_catalog.items():
            pt_file = models_dir / f"{model_name}.pt"
            if pt_file.is_file():
                ckpt = torch.load(pt_file, map_location="cpu", weights_only=True)
                metrics_obj = ckpt.get("metrics", {})
                mv = (
                    db.query(ModelVersion)
                    .filter(ModelVersion.model_name == model_name, ModelVersion.version == "v1.0")
                    .first()
                )
                if not mv:
                    mv = ModelVersion(
                        model_name=model_name,
                        version="v1.0",
                        module_name=mod_name,
                        architecture=arch_label,
                        status="ready",
                        is_active_production=(model_name in {"burgers_pinn", "cylinder_pinn", "airfrans_rans_pinn"}),
                        metrics_json=json.dumps(metrics_obj),
                    )
                    db.add(mv)
                    db.flush()
                    db.add(
                        ModelArtifact(
                            model_version_id=mv.id,
                            artifact_type="checkpoint",
                            file_path=str(pt_file),
                            sha256=sha256_file(pt_file),
                            size_bytes=pt_file.stat().st_size,
                        )
                    )
                else:
                    mv.status = "ready"
                    mv.metrics_json = json.dumps(metrics_obj)

    # Sync evaluation and NASA validation files
    metrics_dir = artifacts_dir / "metrics"
    if metrics_dir.is_dir():
        for mfile, mod_name in [
            ("burgers_metrics.json", "burgers_1d"),
            ("cylinder_metrics.json", "cylinder_wake_2d"),
            ("cavity_metrics.json", "lid_driven_cavity_2d"),
            ("airfrans_comparison.json", "airfrans_2d"),
        ]:
            fp = metrics_dir / mfile
            if fp.is_file() and not db.query(EvaluationRun).filter(EvaluationRun.metrics_file_ref == str(fp)).first():
                db.add(
                    EvaluationRun(
                        module_name=mod_name,
                        model_name=mod_name,
                        metrics_json=fp.read_text(encoding="utf-8"),
                        metrics_file_ref=str(fp),
                    )
                )
        nasa_fp = metrics_dir / "nasa_validation.json"
        if nasa_fp.is_file() and not db.query(ValidationResult).filter(ValidationResult.file_ref == str(nasa_fp)).first():
            nasa_obj = json.loads(nasa_fp.read_text(encoding="utf-8"))
            db.add(
                ValidationResult(
                    benchmark_name="nasa_naca0012",
                    model_name=nasa_obj.get("model_name", "airfrans_rans_pinn"),
                    summary_json=json.dumps(nasa_obj.get("quantitative_metrics", {})),
                    file_ref=str(nasa_fp),
                )
            )

    # Default system settings
    defaults = {
        "registration_enabled": "true",
        "max_upload_kb": "512",
        "default_airfrans_model": "airfrans_rans_pinn",
    }
    for k, v in defaults.items():
        if not db.query(SystemSetting).filter(SystemSetting.key == k).first():
            db.add(SystemSetting(key=k, value=v))

    db.commit()


def create_first_admin(username: str, email: str, password: str, full_name: str = "AeroTwin Administrator") -> User:
    """Create initial administrator safely without hardcoding credentials in source."""
    init_db()
    db = SessionLocal()
    try:
        roles = ensure_roles(db)
        user = db.query(User).filter(User.username == username).first()
        if not user:
            user = User(
                username=username,
                email=email,
                full_name=full_name,
                password_hash=hash_password(password),
                is_active=True,
            )
            db.add(user)
            db.flush()
            db.add(UserRole(user_id=user.id, role_id=roles["admin"].id))
            db.add(
                AuditLog(
                    user_id=user.id,
                    action="admin_initialized",
                    resource=f"user:{username}",
                    details_json=json.dumps({"method": "init_cli"}),
                )
            )
        sync_datasets_and_models_from_disk(db)
        db.commit()
        return user
    finally:
        db.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Initialize AeroTwin DB and first admin user.")
    parser.add_argument("--username", default=os.environ.get("AEROTWIN_INIT_ADMIN_USER", "aerotwin_admin"))
    parser.add_argument("--email", default=os.environ.get("AEROTWIN_INIT_ADMIN_EMAIL", "admin@aerotwin.local"))
    parser.add_argument("--password", default=os.environ.get("AEROTWIN_INIT_ADMIN_PASSWORD", ""))
    args = parser.parse_args()

    pw = args.password.strip()
    generated = False
    if not pw:
        pw = secrets.token_urlsafe(14)
        generated = True

    usr = create_first_admin(args.username, args.email, pw)
    print(f"Initialized database and admin user '{usr.username}' (id={usr.id}).")
    if generated:
        print(f"Generated one-time admin password (save securely): {pw}")
