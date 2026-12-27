# AeroTwin — Architecture, User, Admin & Demonstration Guide

## 1. System Architecture
```
[Browser: Next.js 14 + React Three Fiber + Plotly.js] (127.0.0.1:3000)
          |  REST / JSON + SSE (/api/v1) + JWT Bearer / HTTP-only Cookie
          v
[FastAPI Backend + Security Middleware] (127.0.0.1:8000)
     |                     |
     v                     v
[SQLite / SQLAlchemy]   [ML Inference Engine (PyTorch CUDA/CPU)]
 (20 relational tables)    |-> AirfRANS Surrogates + SDF/Normals
     ^                     |-> Burgers, Cylinder, Cavity PINNs
     |                     |-> NASA Validation & ReportLab PDF/CSV/VTK
[Persistent Training Worker (backend.workers.training_worker)]
```

## 2. User Guide
1. **Sign In / Register**: Open `http://127.0.0.1:3000/login` to create a Researcher account (Argon2 hashed password) or sign in.
2. **Explore Geometries**: Open `/airfoils` to search all 1,684 UIUC airfoils, inspect thickness/camber and outward normals, or upload a custom `.dat` file.
3. **Run Aerodynamic Prediction**: Open `/simulate`, select an airfoil (e.g., `n0012`), configure $\alpha$, $Re$, $U_\infty$, and chord (validated for physical consistency), and click **Run Prediction**. Inspect the 3D field contour, click points to probe values, review surface $C_p$, $C_L$, $C_{Dp}$, and physics residuals, then click **Save Experiment** and export **PDF / CSV / JSON / VTK**.
4. **Inspect PINN Labs & NASA Validation**: Visit `/labs/burgers`, `/labs/cylinder`, `/labs/cavity`, and `/validation/nasa`.

## 3. Admin Guide
1. Initialize the first admin securely via CLI:
   `python -m backend.database.seed --username aerotwin_admin --email admin@aerotwin.local`
2. Sign in as admin and open `/admin` to:
   - Monitor live GPU/CPU/RAM/disk telemetry.
   - Queue, stop, or resume background training jobs (processed by `scripts/start_worker.ps1`).
   - Promote evaluated model checkpoints to active production.
   - Run full SHA-256 dataset integrity verification and database backups.
   - Manage user activation, roles, and security audit logs.
