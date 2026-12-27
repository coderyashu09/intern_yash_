"""Integration, authentication, RBAC authorization, security, and reporting tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient


def _make_test_client() -> TestClient:
    tmp_db = Path(tempfile.gettempdir()) / "aerotwin_pytest.db"
    if tmp_db.exists():
        tmp_db.unlink()
    os.environ["AEROTWIN_DATABASE_URL"] = f"sqlite:///{tmp_db.as_posix()}"

    # Clear cached settings so test DB is used cleanly
    from backend.core.config import get_settings
    get_settings.cache_clear()

    from backend.database.seed import create_first_admin
    create_first_admin("test_admin", "admin@test.local", "AdminStrongPass123!")

    from backend.app.main import create_app
    app = create_app()
    return TestClient(app)


def test_auth_rbac_security_and_workflow():
    with _make_test_client() as client:
        # 1. Health & public endpoints
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert "X-Request-ID" in r.headers
        assert r.headers.get("X-Content-Type-Options") == "nosniff"

        # 2. Register standard researcher user
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "username": "researcher1",
                "email": "res1@test.local",
                "full_name": "Test Researcher",
                "password": "ResearcherPass123!",
            },
        )
        assert reg.status_code == 200

        # 3. Login researcher -> cannot access admin endpoints (403)
        login_res = client.post(
            "/api/v1/auth/login",
            json={"username": "researcher1", "password": "ResearcherPass123!"},
        )
        assert login_res.status_code == 200
        res_token = login_res.json()["access_token"]
        res_headers = {"Authorization": f"Bearer {res_token}"}

        admin_attempt = client.get("/api/v1/admin/users", headers=res_headers)
        assert admin_attempt.status_code == 403

        train_attempt = client.post(
            "/api/v1/training/jobs",
            headers=res_headers,
            json={"module_name": "burgers_1d", "model_tag": "unauth", "epochs": 5},
        )
        assert train_attempt.status_code == 403

        # 4. Path traversal & file upload security checks
        bad_id = client.get("/api/v1/airfoils/..%2F..%2Fetc%2Fpasswd")
        assert bad_id.status_code in (400, 404)

        bad_upload = client.post(
            "/api/v1/airfoils/upload",
            headers=res_headers,
            files={"file": ("evil.exe", b"MZ\x90\x00", "application/octet-stream")},
        )
        assert bad_upload.status_code == 400

        # Valid custom .dat upload
        selig_dat = (
            "CUSTOM TEST\n"
            "1.0 0.0\n0.75 0.03\n0.5 0.06\n0.25 0.05\n0.0 0.0\n0.25 -0.05\n0.5 -0.06\n0.75 -0.03\n1.0 0.0\n"
        )
        good_upload = client.post(
            "/api/v1/airfoils/upload",
            headers=res_headers,
            files={"file": ("custom_foil.dat", selig_dat.encode("utf-8"), "text/plain")},
        )
        assert good_upload.status_code == 200
        assert good_upload.json()["airfoil_id"].startswith("custom_")

        # 5. Experiment save & report export (CSV / JSON / PDF)
        exp = client.post(
            "/api/v1/experiments",
            headers=res_headers,
            json={
                "title": "Pytest NACA0012 Check",
                "module_name": "airfrans_2d",
                "airfoil_id": "n0012",
                "model_name": "airfrans_rans_pinn",
                "params": {"alpha_deg": 5.0, "reynolds": 4.0e6},
                "summary": {"cl_pressure_integrated": 0.54},
            },
        )
        assert exp.status_code == 200
        exp_id = exp.json()["id"]

        for fmt in ["pdf", "csv", "json", "vtk"]:
            rep = client.post(
                "/api/v1/reports",
                headers=res_headers,
                json={"experiment_id": exp_id, "format": fmt},
            )
            assert rep.status_code == 200
            dl = client.get(rep.json()["download_url"], headers=res_headers)
            assert dl.status_code == 200
            assert len(dl.content) > 20

        # 5b. Real AirfRANS inference endpoint + consistency check
        bad_sim = client.post(
            "/api/v1/simulations/airfoil",
            headers=res_headers,
            json={"airfoil_id": "n0012", "alpha_deg": 5.0, "reynolds": 4.0e6, "u_inf": 10.0, "chord": 1.0},
        )
        assert bad_sim.status_code == 422

        sim = client.post(
            "/api/v1/simulations/airfoil",
            headers=res_headers,
            json={"airfoil_id": "n0012", "alpha_deg": 5.0, "reynolds": 4.0e6, "nx": 50, "ny": 40},
        )
        assert sim.status_code == 200
        assert "aerodynamics" in sim.json()

        # 6. Admin login -> list users, verify queue/cancel training job
        adm_login = client.post(
            "/api/v1/auth/login",
            json={"username": "test_admin", "password": "AdminStrongPass123!"},
        )
        assert adm_login.status_code == 200
        adm_headers = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}
        users_resp = client.get("/api/v1/admin/users", headers=adm_headers)
        assert users_resp.status_code == 200
        assert len(users_resp.json()["users"]) >= 2

        t_job = client.post(
            "/api/v1/training/jobs",
            headers=adm_headers,
            json={"module_name": "burgers_1d", "model_tag": "pytest_smoke", "mode": "smoke", "epochs": 5},
        )
        assert t_job.status_code == 200
        c_job = client.post(f"/api/v1/training/jobs/{t_job.json()['id']}/cancel", headers=adm_headers)
        assert c_job.status_code == 200
        assert c_job.json()["status"] == "cancelled"
