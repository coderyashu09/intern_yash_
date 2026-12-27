# AeroTwin — Physics-Informed Neural Networks for Aerodynamic Digital Twin & Fluid Flow Prediction

**Infotact Solutions Internship Project** | Developer: **Yash Kanzariya** (Data Associate L1)

AeroTwin is a complete scientific AI platform combining real CFD/experimental datasets, PyTorch automatic-differentiation Physics-Informed Neural Networks (PINNs), steady turbulent RANS aerodynamic surrogates, NASA TMR NACA 0012 validation, and a full-stack FastAPI + Next.js + Three.js interactive web application.

## 1. Project Architecture
- **`ml/`**: Dataset integrity auditing (`ml/data/audit.py`), parsers (`ml/data/parsers.py`), EDA (`ml/data/eda.py`), lazy chunked HDF5 preprocessing (`ml/preprocessing/airfrans_prep.py`), airfoil SDF & outward-normal engine (`ml/preprocessing/geometry.py`), autograd PDE operators (`ml/physics/equations.py`), training engines (`ml/training/`), inference (`ml/inference/predictor.py`), and NASA validation (`ml/evaluation/nasa_validation.py`).
- **`backend/`**: Versioned FastAPI REST API (`/api/v1`), SQLAlchemy 20-entity database (`backend/database/models.py`), Argon2 + JWT RBAC security (`backend/core/security.py`), persistent background training worker (`backend/workers/training_worker.py`), and PDF/CSV/JSON/VTK reporting (`backend/services/reporting.py`).
- **`frontend/`**: Next.js 14 + TypeScript + Tailwind CSS + Three.js / React Three Fiber 3D scientific viewport + Plotly.js across 17 interactive routes.

## 2. Quickstart (Windows PowerShell)
Raw datasets in `D:\AeroPnn` are treated strictly read-only.

```powershell
cd D:\AeroPnn\AeroTwin

# 1. Verify environment & DB initialization
.\scripts\setup.ps1

# 2. Initialize first admin (only needed once; generates a one-time password if omitted)
$env:PYTHONPATH="D:\AeroPnn\AeroTwin"
.\.venv\Scripts\python.exe -m backend.database.seed --username aerotwin_admin --email admin@aerotwin.local

# 3. Launch Backend (http://127.0.0.1:8000), Worker, and Frontend (http://127.0.0.1:3000)
.\scripts\start_all.ps1
```

- **Frontend App**: `http://127.0.0.1:3000`
- **Backend API & OpenAPI Docs**: `http://127.0.0.1:8000/docs`

## 3. Reproducing Data Engineering, Training & Tests
```powershell
.\scripts\validate_data.ps1       # SHA-256 integrity audit & EDA
.\scripts\preprocess.ps1          # Leakage-free splits & AirfRANS scarce HDF5
.\scripts\train_benchmarks.ps1    # Burgers, Cylinder Wake, Lid-Driven Cavity PINNs
.\scripts\train_airfrans.ps1 35   # AirfRANS MLP Baseline & RANS-Informed ResNet
.\scripts\evaluate.ps1            # NASA TMR NACA 0012 experimental & CFL3D SA validation
.\scripts\run_tests.ps1           # Pytest suite + Ruff lint
```

## 4. Deliverables
- **Final Report (DOCX)**: `reports/AeroTwin_Final_Project_Report.docx`
- **Final Report (PDF)**: `reports/AeroTwin_Final_Project_Report.pdf`
- **Final Presentation (PPTX)**: `presentation/AeroTwin_Final_Presentation.pptx`
- **Dataset Provenance**: `DATA_SOURCES.md`
- **Model Cards**: `MODEL_CARDS.md`
- **Status Tracker**: `PROJECT_STATUS.md`
