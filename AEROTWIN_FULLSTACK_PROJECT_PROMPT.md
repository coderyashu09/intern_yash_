# AeroTwin — Full Professional Full-Stack Project Prompt

Copy everything inside the prompt block below and give it to your AI coding
tool / developer.

```text
You are a senior full-stack ML engineer, CFD/PINN specialist, and product
designer. Build a complete, working, professional-level full-stack project
named "AeroTwin: Physics-Informed Neural Networks for Aerodynamic Digital
Twin" for an Infotact Solutions Data Science / ML internship project.

This is not a demo with fake data. Build a real working application using
the real datasets already present on my Windows PC, test every major flow,
fix errors, and deliver a project that I can run, demonstrate, explain, and
submit with source code, documentation, report, PPT, model evaluation, and
demo.

============================================================
1. PROJECT CONTEXT
============================================================

Project name: AeroTwin
Subtitle: Physics-Informed Neural Networks (PINNs) for Aerodynamic Flow
Prediction and Digital Twin Visualization

Internship domain: Data Science and Machine Learning
Project period: 5 December 2026 to 5 January 2027
Final deliverables required:
- Working source code
- Project documentation
- Project report
- Presentation / PPT
- Model evaluation results
- Final project demonstration

The application must be understandable for a beginner-to-intermediate
Python ML student, but the code quality, UI, architecture, testing, and
documentation must be professional.

Do not invent results. Every metric, chart, prediction, and validation
number shown in the app/report must come from actually running the code on
the real data. Clearly separate:
- measured/computed results
- reference/benchmark values
- limitations and assumptions

============================================================
2. REAL DATA AVAILABLE ON MY PC
============================================================

Root folder:
D:\AeroPnn

Exact structure:

D:\AeroPnn
|
|-- cylinder_nektar_wake.mat
|-- DATA_MANIFEST.md
|
|-- Dataset
|   `-- Dataset
|       |-- manifest.json
|       `-- 1,000 AirfRANS simulation folders
|           `-- Each simulation folder contains:
|               |-- *_internal.vtu
|               |-- *_aerofoil.vtp
|               `-- *_freestream.vtp
|
|-- 01_AirfRANS
|   `-- README_HF_mirror.md
|
|-- 02_PINN_Benchmarks
|   |-- burgers_shock.mat
|   `-- cylinder_nektar_t0_vorticity.mat
|
|-- 03_Airfoil_Geometry_UIUC
|   `-- coord_seligFmt
|       `-- coord_seligFmt
|           `-- 1,684 airfoil coordinate .dat files
|
|-- 04_NASA_NACA0012_Validation
|   |-- n0012points_superbig_clust_fix.dat
|   |-- n0012cp_cfl3d_sa.dat
|   |-- n0012cf_cfl3d_sa.dat
|   |-- n0012clcd_cfl3d_sa.dat
|   |-- CLCD_Ladson_expdata.dat
|   |-- CP_Ladson.dat
|   |-- CP_Gregory_expdata.dat
|   |-- CL_Gregory_expdata.dat
|   |-- 0012.abbottdata.cl.dat
|   |-- 0012.abbottdata.cd.dat
|   `-- 0012.mccroskeydata.cl.dat
|
|-- 05_LidDrivenCavity_Ghia1982
|   `-- ghia_et_al_1982_lid_driven_cavity.dat
|
|-- 06_References
|   `-- Empty; paper links are in DATA_MANIFEST.md
|
`-- EDA
    |-- EDA_SUMMARY.md
    |-- eda_report.json
    |-- airfrans_sample_fields.png
    |-- airfrans_manifest_distributions.png
    |-- burgers_solution.png
    |-- cylinder_wake_snapshot.png
    `-- uiuc_sample_airfoil.png

Verified data facts:
- AirfRANS: 1,000 unique simulations.
- Official AirfRANS splits in manifest.json:
  full_train 800, full_test 200, scarce_train 200,
  reynolds_train 504, reynolds_test 496,
  aoa_train 804, aoa_test 196.
- AirfRANS inlet velocity range: 31.283 to 93.592 m/s.
- AirfRANS angle of attack range: -4.94 to 14.926 degrees.
- Approximate Reynolds number range: 2.0 to 6.0 million for 1 m chord.
- One checked AirfRANS simulation has 181,794 internal points,
  1,025 aerofoil surface points, and 1,735 freestream points.
- AirfRANS fields: U velocity, p pressure, nut turbulent kinematic
  viscosity, implicit_distance, surface Normals.
- Important: AirfRANS stored p is kinematic pressure p/rho in m2/s2 in the
  loader convention. Document this clearly and convert correctly when
  computing Cp, forces, Cl, and Cd.
- Burgers: x shape (256,1), t shape (100,1), usol shape (256,100).
- Cylinder wake: X_star (5000,2), t (200,1), U_star (5000,2,200),
  p_star (5000,200).
- UIUC: 1,684 airfoil .dat files. Sample n0012.dat has 131 points,
  x 0 to 1, y -0.0600172 to 0.0600172.
- NASA NACA 0012 validation includes Ladson experimental data at
  Re 6 million, Mach 0.15, and CFL3D SA reference results.

Never load all 1,000 AirfRANS simulations into RAM at once. Use lazy
loading, point sampling, caching of processed arrays, and batching by
simulation. The app must work on a normal Windows laptop, CPU-first, with
optional CUDA GPU support if available.

============================================================
3. TECH STACK
============================================================

Backend:
- Python 3.11 or 3.12
- FastAPI
- Uvicorn
- Pydantic v2
- SQLAlchemy 2.x
- SQLite for local development, PostgreSQL-ready configuration
- PyTorch for PINN and surrogate models
- NumPy, SciPy, pandas, scikit-learn
- PyVista / VTK for .vtu and .vtp reading
- Matplotlib for publication-quality plots
- ReportLab or WeasyPrint for PDF report generation
- python-pptx for PPT generation
- pytest for backend and ML tests
- Ruff / Black / mypy configuration

Frontend:
- React + Vite + TypeScript
- Tailwind CSS
- React Router
- TanStack Query for API data
- Zustand or Redux Toolkit for app state
- Plotly.js or Recharts for scientific charts
- Three.js / React Three Fiber for interactive 3D airfoil/flow view
- Professional dark + light theme, responsive design, no cheap-looking UI,
  no emoji-based design

DevOps / quality:
- Docker and docker-compose for backend, frontend, and database
- .env.example, never commit secrets
- Git-ready structure with .gitignore
- GitHub Actions CI: lint, type-check, backend tests, frontend build
- Structured logging, health checks, error handling
- README with setup, run, training, evaluation, demo, and troubleshooting

Optional only if time permits:
- Redis + Celery/RQ for long training jobs
- MLflow-style experiment tracking implemented locally in SQLite/files
- WebSocket training progress

Do not add unnecessary complexity that breaks local running. The first
priority is a complete working local application.

============================================================
4. APPLICATION MODULES
============================================================

Build these modules:

A. Dashboard / Home
- Project overview, dataset status, model status, latest metrics
- KPI cards: simulations, airfoil geometries, validation files,
  trained models, best test error, last training run
- Quick links to Dataset Explorer, PINN Lab, AirfRANS Predictor,
  Validation, Reports
- System status: backend, database, data root, GPU/CPU, model files

B. Dataset Explorer
- Show all datasets with source, purpose, path, file count, size, status
- AirfRANS split explorer: full/scarce/reynolds/aoa train-test counts
- Search/filter simulations by inlet velocity, AoA, Reynolds number,
  NACA series
- Simulation detail page:
  - decoded name parameters
  - point counts for internal/aerofoil/freestream
  - field statistics for U, p, nut, implicit_distance
  - 2D field plots: velocity magnitude, pressure, nut, streamlines if
    feasible
  - surface Cp plot
  - download processed CSV/JSON sample
- Burgers, cylinder wake, UIUC, NASA, Ghia dataset detail views with
  shapes, ranges, plots, and explanation

C. Airfoil Geometry Studio
- Search 1,684 UIUC airfoils
- Plot selected airfoil coordinates
- Show thickness, camber estimate, chord, point count
- Compare two airfoils
- Export coordinates CSV
- Use selected geometry as visual reference in predictor/demo

D. PINN Lab — Burgers Equation
- Explain equation: u_t + u*u_x - nu*u_xx = 0, nu = 0.01/pi
- Train a real PyTorch PINN with:
  - initial condition loss
  - boundary condition loss
  - PDE residual loss using autograd
  - optional data loss from burgers_shock.mat
- Configurable hidden layers, neurons, epochs, learning rate, collocation
  points, loss weights, seed
- Live/recorded training loss curves: total, PDE, IC, BC, data
- Compare PINN prediction vs reference solution: heatmap, slices at
  selected t, relative L2 error, MAE, RMSE
- Save checkpoint, config, metrics, plots

E. PINN Lab — Cylinder Wake Navier-Stokes
- Use cylinder_nektar_wake.mat
- Train/validate a PINN for incompressible Navier-Stokes:
  continuity residual, x-momentum residual, y-momentum residual
- Support forward prediction and inverse viscosity/Reynolds estimation if
  feasible
- Sample space-time points; do not use all 1,000,000 points in one batch
- Show velocity/pressure snapshot prediction vs reference, error maps,
  loss curves, relative L2 errors for u, v, p
- Clearly state Re = 100 benchmark assumptions after verifying from data /
  source documentation

F. AirfRANS Aerodynamic Surrogate / PINN-Assisted Model
- Build a trainable model for airfoil flow prediction using official
  AirfRANS splits. Start with full_train/full_test or scarce task for
  laptop feasibility, but code must support all tasks.
- Inputs per point:
  x, y, inlet velocity components, distance to airfoil / SDF,
  surface normal components, surface flag, simulation parameters
  (inlet speed, AoA, Reynolds number, NACA parameters)
- Outputs per point:
  u_x, u_y, p, nut
- Model options:
  baseline MLP, improved MLP with Fourier features, and if feasible a
  point-cloud model. Keep the working baseline mandatory.
- Loss:
  data MSE/Huber + boundary/no-slip loss + continuity residual +
  simplified RANS/Navier-Stokes residual where computable.
  Clearly document which physics terms are exact, approximate, or omitted.
- Training pipeline:
  point sampling per simulation, normalization statistics saved,
  train/validation/test separation without leakage, early stopping,
  checkpointing, seed control, CPU/GPU support, resume training
- Evaluation:
  per-field MAE, RMSE, relative L2, R2 where meaningful;
  surface pressure error; Cp curve comparison;
  Cl/Cd estimation from surface pressure/viscous terms if implemented,
  otherwise clearly mark as future work and do not fake coefficients.
- Prediction page:
  select simulation or enter inlet velocity + AoA + airfoil parameters,
  run prediction, show predicted vs CFD fields, error field, Cp plot,
  metrics table, export results

G. NASA Validation
- Parse NASA NACA 0012 files correctly, including multi-zone Ladson data
- Plot experimental Cl vs alpha, Cd vs alpha, Cd vs Cl
- Plot CFL3D SA reference points
- Plot Cp and Cf distributions where data allows
- Compare model/benchmark values only under matched conditions; show
  condition mismatch warnings for Reynolds number, Mach, airfoil, AoA
- Stall-region explanation based on actual plotted data

H. Experiments and Model Registry
- List training runs with config, dataset split, seed, device, duration,
  metrics, checkpoint path, status
- Compare runs in table and charts
- Mark best model, load model for prediction
- Store run metadata in database and artifacts in files

I. Reports and Presentation
- Generate project report PDF from real computed results
- Generate PPT with title, problem, data, methodology, PINN equations,
  architecture, EDA, training, evaluation, validation, demo screenshots,
  limitations, future work, references
- Export metrics CSV/JSON, plots PNG, prediction CSV
- Report must include dataset citations, licence/attribution notes,
  assumptions, limitations, and reproducibility instructions

J. Admin / Settings
- Configure data root path, defaulting to D:\AeroPnn
- Check data availability and missing files
- Configure device CPU/GPU, sampling limits, cache folder
- View logs and health status

============================================================
5. BACKEND API REQUIREMENTS
============================================================

Implement clean REST APIs with OpenAPI documentation, for example:

GET  /api/health
GET  /api/system/status
GET  /api/datasets
GET  /api/datasets/{dataset_id}
GET  /api/airfrans/splits
GET  /api/airfrans/simulations?task=full&split=train&min_velocity=&max_velocity=&min_aoa=&max_aoa=&search=&page=&page_size=
GET  /api/airfrans/simulations/{name}
GET  /api/airfrans/simulations/{name}/fields?field=velocity|pressure|nut&sample=
GET  /api/airfrans/simulations/{name}/surface-cp
GET  /api/burgers/summary
GET  /api/cylinder/summary
GET  /api/cylinder/snapshot?t_index=
GET  /api/uiuc/airfoils?search=&page=&page_size=
GET  /api/uiuc/airfoils/{name}
GET  /api/nasa/summary
GET  /api/nasa/cl-cd
GET  /api/nasa/cp
GET  /api/nasa/cf
POST /api/pinn/burgers/train
POST /api/pinn/cylinder/train
POST /api/airfrans/train
GET  /api/experiments
GET  /api/experiments/{run_id}
POST /api/predict/airfrans
POST /api/reports/generate
GET  /api/reports/{report_id}/download

Requirements:
- Validate all inputs with Pydantic.
- Return consistent success/error JSON.
- Pagination and filtering for large lists.
- Cache expensive dataset scans and processed simulation samples.
- Never expose arbitrary filesystem access. Only allow configured data root.
- Training endpoints must create experiment records and return run IDs.
- Long jobs must not freeze the API; use background tasks/job runner.
- Include request IDs, logging, and meaningful HTTP status codes.

============================================================
6. DATABASE DESIGN
============================================================

Create tables/models for:
- datasets
- simulations (indexed AirfRANS metadata cache)
- airfoil_geometries
- experiments / training_runs
- model_artifacts
- evaluation_metrics
- predictions
- reports
- app_settings
- audit_logs if feasible

Store large arrays/plots/checkpoints as files, not database blobs.
Store file paths, hashes, sizes, configs, metrics, and timestamps in DB.

============================================================
7. FRONTEND DESIGN REQUIREMENTS
============================================================

Design a premium engineering dashboard:
- Left sidebar navigation, top bar with search/theme/system status
- Dark engineering theme with blue/cyan accent and clean light theme
- Cards, tables, filters, tabs, modals, toasts, loading skeletons
- Scientific plots with titles, axis labels, units, legends, colorbars
- Interactive 3D airfoil view with rotate/zoom and field-color overlay if
  feasible; fallback to 2D canvas/Plotly if WebGL is unavailable
- Responsive layout for laptop and tablet; usable on mobile
- Accessibility: keyboard focus, labels, contrast, alt text
- No placeholder text, no fake metrics, no broken buttons
- Every page must handle loading, empty, and error states

Pages:
1. Dashboard
2. Dataset Explorer
3. Simulation Detail
4. Airfoil Geometry Studio
5. Burgers PINN Lab
6. Cylinder Wake PINN Lab
7. AirfRANS Predictor
8. NASA Validation
9. Experiments
10. Reports
11. Settings

============================================================
8. ML / PHYSICS CORRECTNESS RULES
============================================================

- Use official AirfRANS splits; never randomly mix train/test and then
  claim official benchmark performance.
- Prevent leakage: normalization statistics only from training data.
- Save train/validation/test simulation names for every run.
- Use fixed seeds and record them.
- Report metrics separately for u_x, u_y, p, nut, velocity magnitude,
  surface points, and volume points.
- For PINNs, show PDE residual loss separately from data loss.
- Use automatic differentiation correctly; test derivative code.
- Document equations, boundary conditions, initial conditions,
  nondimensionalization, and units.
- Do not claim flight certification, real aircraft telemetry, or company
  proprietary validation. This is a public-data CFD/PINN digital-twin
  prototype.
- If a full AirfRANS model is too heavy for the laptop, implement a
  documented subset/sampling mode that actually trains and evaluates,
  while keeping code scalable to more simulations.

============================================================
9. PROJECT STRUCTURE
============================================================

Create a clean monorepo, for example:

aerotwin/
|-- backend/
|   |-- app/
|   |   |-- api/
|   |   |-- core/
|   |   |-- db/
|   |   |-- models/
|   |   |-- schemas/
|   |   |-- services/
|   |   |-- ml/
|   |   |   |-- data/
|   |   |   |-- pinn/
|   |   |   |-- surrogate/
|   |   |   `-- evaluation/
|   |   `-- main.py
|   |-- tests/
|   |-- requirements.txt
|   `-- Dockerfile
|-- frontend/
|   |-- src/
|   |   |-- components/
|   |   |-- pages/
|   |   |-- hooks/
|   |   |-- services/
|   |   |-- store/
|   |   `-- types/
|   |-- package.json
|   `-- Dockerfile
|-- data/                  # only small processed/cache files, not raw GB data
|-- artifacts/
|   |-- checkpoints/
|   |-- plots/
|   |-- reports/
|   `-- exports/
|-- notebooks/             # EDA and experiment notebooks
|-- docs/
|   |-- ARCHITECTURE.md
|   |-- DATA.md
|   |-- ML_METHODOLOGY.md
|   |-- API.md
|   `-- USER_GUIDE.md
|-- scripts/
|   |-- check_data.py
|   |-- index_airfrans.py
|   |-- train_burgers.py
|   |-- train_cylinder.py
|   |-- train_airfrans.py
|   `-- evaluate.py
|-- docker-compose.yml
|-- .env.example
|-- .gitignore
`-- README.md

============================================================
10. IMPLEMENTATION PLAN
============================================================

Work in this order and verify each stage before moving ahead:

Phase 1: Project skeleton, config, database, health API, frontend shell
Phase 2: Dataset indexing and Dataset Explorer APIs/pages
Phase 3: AirfRANS simulation detail, field plots, surface Cp
Phase 4: UIUC geometry studio and NASA validation
Phase 5: Burgers PINN training + evaluation + UI
Phase 6: Cylinder wake PINN training + evaluation + UI
Phase 7: AirfRANS surrogate/PINN-assisted training + prediction + UI
Phase 8: Experiments registry, reports PDF/PPT, exports
Phase 9: Tests, Docker, CI, documentation, final polish
Phase 10: Final end-to-end verification and demo script

After each phase:
- run relevant tests
- run backend and frontend
- check browser console and API errors
- verify data values against source files
- update README/docs
- report what was completed, what was tested, and known limitations

============================================================
11. TESTING AND ACCEPTANCE CRITERIA
============================================================

The project is complete only when all are true:

- Backend starts with one documented command.
- Frontend starts with one documented command.
- Docker Compose starts the full stack, or any Docker limitation is
  documented with a working local alternative.
- Data checker confirms AirfRANS 1,000 simulations, UIUC 1,684 files,
  NASA 11 files, Burgers, cylinder wake/vorticity, and Ghia data.
- Dataset Explorer shows real counts and real simulation metadata.
- One AirfRANS simulation opens with real field plots and statistics.
- UIUC airfoil search and plot work.
- NASA Cl/Cd/Cp/Cf views work with real parsed data.
- Burgers PINN trains, saves checkpoint, and reports real error metrics.
- Cylinder PINN trains or runs a documented sampled training mode and
  reports real u/v/p errors.
- AirfRANS model trains in subset/sampling mode, predicts on held-out test
  simulations, and reports real per-field metrics.
- Prediction page compares predicted vs CFD fields and error.
- Experiments page lists real runs and metrics.
- PDF report and PPT generate from real results.
- Backend tests pass. Frontend production build passes.
- No fake/demo metrics, no placeholder pages, no broken navigation.
- README explains setup, data path, training, evaluation, demo flow,
  architecture, limitations, and references.

Include tests for:
- AirfRANS name parsing and split loading
- .mat file shape loading
- UIUC coordinate parsing
- NASA multi-zone parsing
- normalization and inverse normalization
- PINN derivative/residual functions
- metric calculations
- API health, datasets, simulations, prediction validation errors

============================================================
12. DOCUMENTATION AND SUBMISSION OUTPUT
============================================================

Create:
- README.md with screenshots placeholders replaced by real screenshots
  after UI is built
- docs/ARCHITECTURE.md with system diagram description
- docs/DATA.md with dataset sources, paths, licences, citations
- docs/ML_METHODOLOGY.md with equations, losses, training, evaluation
- docs/API.md
- docs/USER_GUIDE.md with demo walkthrough
- Final report PDF
- Final presentation PPT
- Demo script: exact clicks and talking points for 5-minute and
  10-minute demonstrations
- Viva Q&A notes: likely mentor questions with honest answers based on
  the actual implementation and results

References to include:
- Bonnet et al., AirfRANS, NeurIPS 2022 Datasets and Benchmarks,
  arXiv:2212.07564
- Raissi, Perdikaris, Karniadakis, Physics-informed neural networks,
  Journal of Computational Physics 2019, DOI 10.1016/j.jcp.2018.10.045
- NASA Turbulence Modeling Resource, NACA 0012 validation
- UIUC Airfoil Coordinates Database
- Ghia, Ghia, Shin 1982 lid-driven cavity benchmark

============================================================
13. WORKING RULES FOR YOU
============================================================

- First inspect the existing D:\AeroPnn data and DATA_MANIFEST.md.
- Do not delete, move, rename, or modify raw datasets.
- Put generated code/artifacts in a separate project folder, for example
  D:\AeroPnn_Project, unless I explicitly choose another location.
- Ask me only for decisions that materially change scope. Otherwise make
  sensible professional choices and document them.
- Build incrementally; do not dump thousands of lines without testing.
- After writing code, run it. After building UI, open and test it.
- If training is slow, implement sampling/subset mode and prove the full
  pipeline works end-to-end.
- Never hard-code fake metrics or screenshots.
- Keep code readable with comments/docstrings where physics or data logic
  is non-obvious, so I can explain it in viva.
- At the end, give me:
  1. exact run commands
  2. folder structure
  3. features completed
  4. tests run and results
  5. model metrics from real runs
  6. report/PPT/demo file locations
  7. known limitations
  8. next improvements

Start now with Phase 1, but first print your implementation plan, chosen
project folder, environment checks, and data verification result.
```
