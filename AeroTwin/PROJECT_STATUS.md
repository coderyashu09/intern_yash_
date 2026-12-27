# AeroTwin — Project Status Tracker

Last Updated: 2026-12-27

## Phase Progress
- [x] Phase 0: Environment discovery (Windows 11, i7-13620H, 15.64 GiB RAM, RTX 4060 Laptop GPU 8 GiB VRAM, Python 3.12.15 venv with PyTorch 2.14.1+cu126, Node v24.12.0)
- [x] Phase 1: Workspace audit & SHA-256 dataset integrity verification (1,000/1,000 AirfRANS complete, 11 NASA, 1,684 UIUC, 3 MAT, Ghia dat)
- [x] Phase 2: Data engineering, HDF5 preprocessing (`data/processed/airfrans_scarce.h5`), leakage-free splits (`data/splits/airfrans_splits.json`)
- [x] Phase 3: Physics verification (Burgers, Cylinder Wake, Cavity, Steady RANS with autograd chain rule & variable `nut` stress divergence)
- [x] Phase 4: Model training (All 8 checkpoints trained & saved on RTX 4060 GPU)
- [x] Phase 5: Scientific validation (Held-out AirfRANS test suite, Ghia cavity, NASA NACA 0012 validation)
- [x] Phase 6: FastAPI backend, SQLite/SQLAlchemy 20-table DB, Argon2+JWT RBAC, persistent worker, PDF/CSV/JSON/VTK reporting
- [x] Phase 7: Next.js 14 + Three.js / R3F 3D viewport + Plotly.js across 17 routes (`next build` passed)
- [x] Phase 8: Full-stack integration (DB seeded and synced with live checkpoints)
- [x] Phase 9: Security, unit, integration, lint, and browser E2E testing
- [x] Phase 10: Windows PowerShell scripts, Docker/Compose config, DOCX/PDF final report, PPTX final presentation

## Model Readiness
| Model | Status | Key Measured Result |
|---|---|---|
| `burgers_baseline` | Ready | Rel L2 = 0.2254, R² = 0.9492, PDE MSE = 1.9737 |
| `burgers_pinn` | Ready | Rel L2 = 0.0385, R² = 0.9985, PDE MSE = 7.77e-4 |
| `cylinder_baseline` | Ready | Recon u Rel L2 = 0.1666, Cont MSE = 4.56e-3 |
| `cylinder_pinn` | Ready | Recon u Rel L2 = 0.1691, Continuity MSE = 3.55e-3 (see MODEL_CARDS.md) |
| `cavity_pinn_re100` | Ready | u RMSE vs Ghia = 0.1193, v RMSE = 0.1363 |
| `cavity_pinn_re1000` | Ready | u RMSE vs Ghia = 0.2572, v RMSE = 0.3105 |
| `airfrans_mlp_baseline` | Ready | ux L2 = 0.2808, Cl MAE = 0.1969, Norm Cont RMS = 2.936 |
| `airfrans_rans_pinn` | Ready | ux L2 = 0.2778, Cl MAE = 0.1763, Norm Cont RMS = 0.415 |

## Known Limitations & Remaining Work
- AirfRANS models were trained on the `scarce` task subset (170 train / 30 val / 100 test cases, 35 epochs) to fit local laptop compute cleanly; full 800-case training configuration (`configs/project_config.yaml` `full` profile) is supported via `airfrans_prep.py` + `train_airfrans.py`.
- Cylinder wake PINN and Cavity Re=1000 can be further improved with L-BFGS refinement and streamfunction formulation.
- Docker Desktop is not installed on this Windows host; Dockerfile and `docker-compose.yml` are provided for containerized deployment, while native Windows PowerShell scripts run directly.
