"""Persistent background worker executing queued training jobs outside HTTP handlers."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.database.models import TrainingJob, TrainingMetric
from backend.database.seed import sync_datasets_and_models_from_disk
from backend.database.session import SessionLocal, init_db
from ml.training.train_airfrans import train_airfrans_model
from ml.training.train_burgers import train_burgers_suite
from ml.training.train_cavity import train_cavity_suite
from ml.training.train_cylinder import train_cylinder_suite
from ml.utils.config import load_config


def execute_training_job(job_id: int) -> None:
    """Execute a single queued TrainingJob by ID with live DB metrics & cancellation check."""
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if not job or job.status not in {"queued", "resuming"}:
            return
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        cfg = json.loads(job.config_json or "{}")
        logs_dir = Path(load_config()["paths"]["app_root"]) / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / f"train_job_{job.id}.log"
        job.log_path = str(log_file)
        db.commit()

        def _append_log(msg: str) -> None:
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(f"[{datetime.now(timezone.utc).isoformat()}] {msg}\n")

        def _cancel_check() -> bool:
            db.refresh(job)
            return bool(job.cancel_requested)

        def _progress_cb(rec: dict) -> None:
            ep = int(rec.get("epoch", 0))
            tot = max(int(job.total_epochs), 1)
            job.current_epoch = ep
            job.progress_pct = min(100.0, round(100.0 * ep / tot, 2))
            db.add(TrainingMetric(training_job_id=job.id, epoch=ep, metrics_json=json.dumps(rec)))
            db.commit()
            _append_log(json.dumps(rec))

        _append_log(f"Starting training job {job.id}: module={job.module_name}, config={cfg}")

        if job.module_name == "burgers_1d":
            out = train_burgers_suite(
                mode=cfg.get("mode", "smoke"),
                progress_cb=_progress_cb,
                tag_prefix=cfg.get("tag_prefix", ""),
            )
            job.checkpoint_path = out["pinn"]["checkpoint"]
        elif job.module_name == "cylinder_wake_2d":
            out = train_cylinder_suite(mode=cfg.get("mode", "smoke"), progress_cb=_progress_cb)
            job.checkpoint_path = out["pinn"]["checkpoint"]
        elif job.module_name == "lid_driven_cavity_2d":
            out = train_cavity_suite(reynolds_list=cfg.get("reynolds_list", [100]))
            job.checkpoint_path = out["results"][str(cfg.get("reynolds_list", [100])[0])]["checkpoint"]
        elif job.module_name == "airfrans_2d":
            resume_ckpt = Path(cfg["resume_checkpoint"]) if cfg.get("resume_checkpoint") else None
            out = train_airfrans_model(
                arch=cfg.get("arch", "rans_resnet"),
                use_physics=bool(cfg.get("use_physics", True)),
                epochs=int(cfg.get("epochs", 15)),
                hidden_dim=int(cfg.get("hidden_dim", 192)),
                num_layers=int(cfg.get("num_layers", 5)),
                lr=float(cfg.get("lr", 1e-3)),
                physics_weight=float(cfg.get("physics_weight", 0.05)),
                resume_checkpoint=resume_ckpt,
                cancel_check=_cancel_check,
                progress_cb=_progress_cb,
                tag=job.model_tag,
            )
            job.checkpoint_path = out["metrics"]["checkpoint"]
            if out["metrics"].get("cancelled"):
                job.status = "cancelled"
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
                _append_log("Training cancelled by operator.")
                return
        else:
            raise ValueError(f"Unsupported training module: {job.module_name}")

        job.status = "completed"
        job.progress_pct = 100.0
        job.completed_at = datetime.now(timezone.utc)
        sync_datasets_and_models_from_disk(db)
        db.commit()
        _append_log("Training job completed and model registry synced.")
    except Exception as exc:
        db.rollback()
        j = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if j:
            j.status = "failed"
            j.error_message = str(exc)
            j.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def run_worker_loop(poll_seconds: float = 2.0) -> None:
    """Continuously poll SQLite/SQLAlchemy queue for training jobs."""
    init_db()
    print("AeroTwin persistent training worker started. Polling for queued jobs...")
    while True:
        db = SessionLocal()
        try:
            next_job = (
                db.query(TrainingJob)
                .filter(TrainingJob.status.in_(["queued", "resuming"]))
                .order_by(TrainingJob.created_at.asc())
                .first()
            )
            job_id = next_job.id if next_job else None
        finally:
            db.close()

        if job_id is not None:
            execute_training_job(job_id)
        else:
            time.sleep(poll_seconds)


if __name__ == "__main__":
    run_worker_loop()
