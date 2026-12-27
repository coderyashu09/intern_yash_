# AeroTwin-PINNs
Physics-Informed Neural Networks for Aerodynamic Digital Twin and Fluid Flow Prediction

**Infotact Solutions Internship Project** | Developer: **Yash Kanzariya** (Data Associate L1)

## Repository Layout
- **`AeroTwin/`** — Complete full-stack scientific AI application:
  - `AeroTwin/ml/` — Dataset auditing, parsers, EDA, lazy HDF5 preprocessing, geometry SDF/normals engine, autograd PDE residuals, training engines, inference, and NASA validation.
  - `AeroTwin/backend/` — FastAPI (`/api/v1`), SQLAlchemy 20-table DB, Argon2 + JWT RBAC security, persistent background training worker, PDF/CSV/JSON/VTK reporting.
  - `AeroTwin/frontend/` — Next.js 14 + TypeScript + Tailwind CSS + Three.js / React Three Fiber 3D scientific viewport + Plotly.js.
  - `AeroTwin/artifacts/` — Trained PyTorch checkpoints (`models/*.pt`), evaluation JSON metrics (`metrics/*.json`), and high-res scientific plots (`plots/*.png`).
  - `AeroTwin/reports/` & `AeroTwin/presentation/` — Final project reports (`DOCX`, `PDF`) and presentation (`PPTX`).
  - `AeroTwin/scripts/` & `AeroTwin/tests/` — Windows PowerShell automation scripts and unit/physics/security/E2E tests.
- **`01_AirfRANS/`**, **`02_PINN_Benchmarks/`**, **`03_Airfoil_Geometry_UIUC/`**, **`04_NASA_NACA0012_Validation/`**, **`05_LidDrivenCavity_Ghia1982/`**, **`EDA/`**, **`cylinder_nektar_wake.mat`**, **`DATA_MANIFEST.md`** — Original benchmark, validation, and airfoil coordinate files.

> **Note on `Dataset/Dataset` (AirfRANS 1,000 VTU/VTP cases, 14.3 GiB)**: The raw 14.3 GiB AirfRANS volume-mesh archive and derived HDF5 cache (`airfrans_scarce.h5`) are excluded via `.gitignore` because they exceed GitHub's repository and file-size limits. See [DATA_MANIFEST.md](DATA_MANIFEST.md) for the official AirfRANS download instructions.

See [AeroTwin/README.md](AeroTwin/README.md) for installation, startup commands, and documentation.
