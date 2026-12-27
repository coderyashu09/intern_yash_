"""Test persistent background training worker execution end-to-end on smoke config."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def test_background_worker_smoke_execution():
    tmp_db = Path(tempfile.gettempdir()) / "aerotwin_worker_pytest.db"
    if tmp_db.exists():
        tmp_db.unlink()
    os.environ["AEROTWIN_DATABASE_URL"] = f"sqlite:///{tmp_db.as_posix()}"

    from backend.core.config import get_settings
    get_settings.cache_clear()

    from backend.database.models import TrainingJob, TrainingMetric
    from backend.database.session import SessionLocal, init_db
    from backend.workers.training_worker import execute_training_job

    init_db()
    db = SessionLocal()
    try:
        job = TrainingJob(
            module_name="burgers_1d",
            model_tag="burgers_worker_smoke",
            status="queued",
            config_json=json.dumps({"mode": "smoke", "tag_prefix": "smoke_test_"}),
            total_epochs=500,
        )
        db.add(job)
        db.commit()
        job_id = job.id
    finally:
        db.close()

    execute_training_job(job_id)

    db = SessionLocal()
    try:
        done = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        assert done is not None
        assert done.status == "completed"
        assert done.progress_pct == 100.0
        assert Path(done.checkpoint_path).is_file()
        metrics_cnt = db.query(TrainingMetric).filter(TrainingMetric.training_job_id == job_id).count()
        assert metrics_cnt > 0
    finally:
        db.close()
        for p in [
            Path("D:/AeroPnn/AeroTwin/artifacts/models/smoke_test_burgers_baseline.pt"),
            Path("D:/AeroPnn/AeroTwin/artifacts/models/smoke_test_burgers_pinn.pt"),
            Path("D:/AeroPnn/AeroTwin/artifacts/metrics/smoke_test_burgers_metrics.json"),
            Path("D:/AeroPnn/AeroTwin/artifacts/plots/smoke_test_burgers_comparison.png"),
        ]:
            if p.exists():
                p.unlink()
