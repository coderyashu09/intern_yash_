# AeroTwin — Physics-Informed Neural Networks (PINNs)
## Required Data Manifest

Prepared: 27 December 2026
Project folder on Yash's PC: `D:\AeroPnn`

## 1. Project assignment summary

Source: Infotact Solutions project assignment letter shared by Yash on
27 December 2026 (`Kanzariya_Yash-Project-Assignment.pdf`).

- Project: **"AeroTwin": Physics-Informed Neural Networks (PINNs)**
- Internship domain: Data Science and Machine Learning
- Project start date in letter: **5 December 2026**
- Project end date in letter: **5 January 2027**
- Project completion duration in letter: **1 month**
- Expected work: understand requirements, collect and preprocess relevant
  datasets, perform EDA, design/develop/evaluate ML models, document
  methodology and outcomes, maintain version control and code documentation,
  give periodic progress updates, and complete within the timeline.
- Deliverables in letter: source code, project documentation, project report,
  presentation (PPT), model evaluation results, and final project
  demonstration, where applicable.
- Terms in letter: submitted work must be original and free from plagiarism;
  confidential internship information must not be disclosed to a third party.

Important limitation: the letter gives the project title and generic
deliverables, but it does **not** specify a dataset, governing equations,
model architecture, accuracy target, report template, submission portal, or
mentor evaluation rubric. The data pack below is therefore a technically
sound standard PINN/aerodynamics pack based on original public sources. It
should be confirmed with the assigned mentor, especially the exact expected
output and whether public datasets are approved for the submission.

## 2. Recommended project scope

Use three connected levels so the final demo is achievable and explainable:

1. **Core airfoil model — AirfRANS**
   Predict steady 2D airfoil flow fields: velocity components, pressure
   divided by density, and turbulent kinematic viscosity. Inputs include
   spatial coordinates, inlet velocity, distance to the airfoil, and surface
   normals where applicable. Add physics losses for incompressibility and
   steady RANS momentum residuals, with the exact residual form documented
   and its approximations stated honestly.

2. **Unsteady Navier–Stokes validation — cylinder wake**
   Use the Raissi et al. cylinder-wake data to demonstrate a time-dependent
   PINN/inverse problem: velocity and pressure in the wake at Reynolds
   number 100, with Navier–Stokes residuals. The companion initial-vorticity
   file is included below.

3. **Simple PDE sanity check — Burgers equation**
   Use the Raissi et al. Burgers shock data as a small, fast test that the
   PINN implementation, automatic differentiation, collocation sampling,
   and loss weighting work before using the larger airfoil data.

External validation:

4. **NASA NACA 0012 validation data**
   Compare surface pressure coefficient, lift coefficient, and drag
   coefficient against NASA Turbulence Modeling Resource experimental and
   CFL3D reference files. This is validation data, not a replacement for
   AirfRANS training data. Conditions differ, so do not mix the datasets
   without documenting Reynolds number, Mach number, angle of attack,
   transition/tripping, and digitisation uncertainty.

Geometry/demo support:

5. **UIUC Airfoil Coordinates Database**
   Real airfoil coordinate files for geometry plotting, signed-distance /
   normal calculation experiments, and demo inputs for airfoils outside the
   training examples. Coordinates alone do not provide flow labels.

Optional extension only if time remains:

6. **Ghia et al. lid-driven cavity benchmark**
   Classic centreline velocity tables for an independent incompressible
   Navier–Stokes check. This is not required for the core AeroTwin airfoil
   result and should not delay AirfRANS, cylinder wake, evaluation, report,
   or PPT work.

## 3. Current status in `D:\AeroPnn`

Checked on Yash's PC on 27 December 2026.

### Already present before this data pack

| File | Status | Size checked |
|---|---|---:|
| `D:\AeroPnn\cylinder_nektar_wake.mat` | Present | 24,081,984 bytes (about 23.0 MiB) |
| `D:\AeroPnn\Unconfirmed 724538.crdownload` | **Incomplete/unconfirmed browser download; do not use as a dataset** | 2,652,965 bytes when checked |

AirfRANS update, 27 December 2026: the extracted dataset is now present at
`D:\AeroPnn\Dataset\Dataset`. Yash reported it done at 12:08 IST, and a PC
check verified **1,000 simulation folders** plus `manifest.json`
(187,191 bytes, beginning with the official `full_train` split). A sample
simulation folder contained the expected three files: `_internal.vtu`,
`_freestream.vtp`, and `_aerofoil.vtp`. No `Dataset.zip` archive was retained
inside `D:\AeroPnn` at check time. The old 2,652,965-byte
`Unconfirmed 724538.crdownload` partial file is still present at the
`D:\AeroPnn` root and is **not** the dataset; do not use it. It can be
removed later only with Yash's confirmation.

### Downloaded and saved during this task

| Folder/file | Purpose | Size checked |
|---|---|---:|
| `Dataset\Dataset\` | Extracted AirfRANS dataset: 1,000 simulation folders + `manifest.json` (187,191 bytes); sample simulation verified with `_internal.vtu`, `_freestream.vtp`, `_aerofoil.vtp` | Archive not retained in `D:\AeroPnn` |
| `02_PINN_Benchmarks\burgers_shock.mat` | 1D Burgers PINN sanity check | 207,944 bytes |
| `02_PINN_Benchmarks\cylinder_nektar_t0_vorticity.mat` | Companion initial-vorticity data for cylinder-wake PINN work | 1,073,687 bytes |
| `04_NASA_NACA0012_Validation\` — 11 `.dat` files | NASA experimental/CFL3D NACA 0012 validation and surface points | 921,690 bytes total |
| `03_Airfoil_Geometry_UIUC\coord_seligFmt.zip` | UIUC airfoil coordinates, official archive; verified zip test passed with 1,684 `.dat` files; SHA-256 `83d0ed6a4ce18ac5a1b7793695489b7252fa2654eb96ddf40ccc4e35629c00fd` | 1,061,114 bytes |
| `05_LidDrivenCavity_Ghia1982\ghia_et_al_1982_lid_driven_cavity.dat` | Optional Ghia centreline benchmark transcription | 2,017 bytes |

### Still pending

| Item | Status | Action |
|---|---|---|
| Reference PDFs | Links only in this manifest | Download from arXiv links below into `06_References` if offline copies are wanted. Papers are references, not training data. |

## 4. Required data — original sources and download links

### A. AirfRANS — core training/testing data — REQUIRED

- Official documentation:
  https://airfrans.readthedocs.io/en/latest/notes/dataset.html
- Official preprocessed dataset archive:
  https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip
- Paper abstract:
  https://arxiv.org/abs/2212.07564
- Paper PDF:
  https://arxiv.org/pdf/2212.07564

What it contains, per official documentation:

- 1,000 steady incompressible RANS simulations over NACA 4- and 5-digit
  series airfoils in a subsonic regime.
- Reynolds number: 2 million to 6 million.
- Angle of attack: -5 degrees to 15 degrees.
- Four ML tasks: full data (800 train / 200 test), scarce data
  (200 train / same 200 test), Reynolds extrapolation, and angle-of-attack
  extrapolation.
- Preprocessed simulations are cropped and stored as `.vtu` / `.vtp` files
  with the minimum required fields. Internal-field files keep pressure,
  velocity, turbulent viscosity, and distance function; airfoil-surface
  files keep pressure, velocity, turbulent viscosity, and normals;
  freestream files keep pressure, velocity, and turbulent viscosity.

Use in AeroTwin:

- Main supervised field-regression training and held-out testing.
- Official split manifest inside the archive must be used for comparable
  results; do not create a random split and then compare it with published
  AirfRANS task scores.
- Start with the scarce/full task subset that the laptop can handle, sample
  points per simulation, and scale only after the training loop and physics
  residual are verified.
- Report errors separately for velocity, pressure, and turbulent viscosity;
  also report surface-pressure and force-related errors if calculated.

Do **not** also download these unless a specific need is approved:

- Raw OpenFOAM archive:
  https://data.isir.upmc.fr/extrality/NeurIPS_2022/OF_dataset.zip
  Reason: the preprocessed archive is the ML-ready version. Raw OpenFOAM
  cases are only needed to rerun/inspect CFD cases with OpenFOAM knowledge.
- PyTorch Geometric version:
  https://data.isir.upmc.fr/extrality/pytorch_geometric/AirfRANS.zip
  Reason: this is an alternative processed representation of AirfRANS.
  Downloading both representations duplicates storage and can confuse which
  split/features were used. Choose one representation for the project and
  document it.

Licence/attribution note: cite Bonnet et al. and the AirfRANS dataset in the
report, code README, and PPT. Check the dataset licence terms before any
redistribution of the data itself.

### B. Raissi et al. PINN benchmark data — REQUIRED

Original repository:
https://github.com/maziarraissi/PINNs

Files:

1. Cylinder wake — already present at `D:\AeroPnn\cylinder_nektar_wake.mat`
   - Direct file:
     https://raw.githubusercontent.com/maziarraissi/PINNs/master/main/Data/cylinder_nektar_wake.mat
   - Flow past a circular cylinder, Reynolds number 100, nondimensional
     diameter and free-stream velocity, kinematic viscosity 0.01 in the
     original setup.
   - Wake velocity and pressure data for unsteady Navier–Stokes PINN
     validation/inverse modelling.

2. Cylinder initial vorticity — downloaded
   - Saved as:
     `D:\AeroPnn\02_PINN_Benchmarks\cylinder_nektar_t0_vorticity.mat`
   - Direct file:
     https://raw.githubusercontent.com/maziarraissi/PINNs/master/main/Data/cylinder_nektar_t0_vorticity.mat
   - Companion file used by the original Navier–Stokes PINN example.

3. Burgers shock — downloaded
   - Saved as:
     `D:\AeroPnn\02_PINN_Benchmarks\burgers_shock.mat`
   - Direct file:
     https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat
   - Small 1D nonlinear PDE benchmark for implementation verification.

References:

- Part I abstract: https://arxiv.org/abs/1711.10561
- Part I PDF: https://arxiv.org/pdf/1711.10561
- Part II abstract: https://arxiv.org/abs/1711.10566
- Part II PDF: https://arxiv.org/pdf/1711.10566
- Journal article: Raissi, Perdikaris & Karniadakis, “Physics-informed
  neural networks: A deep learning framework for solving forward and inverse
  problems involving nonlinear partial differential equations,” Journal of
  Computational Physics 378 (2019), 686–707.
  DOI: https://doi.org/10.1016/j.jcp.2018.10.045

Originality note: use the data and cite the paper/repository. Do not copy
the repository code into the company submission and present it as original
work. Implement the project code independently and document any library or
reference used.

### C. NASA NACA 0012 validation pack — REQUIRED for external validation

Intro page:
https://tmbwg.github.io/turbmodels/naca0012_val.html

SA-model results page:
https://tmbwg.github.io/turbmodels/naca0012_val_sa.html

Case summary from NASA Turbulence Modeling Resource:

- 2D NACA 0012 airfoil validation case.
- Essentially incompressible conditions; compressible CFD codes are
  recommended to run at Mach 0.15.
- Reynolds number per chord: 6 million for the main validation case.
- Quantities of interest: lift coefficient vs angle of attack, drag
  coefficient vs lift coefficient, surface pressure coefficient vs x/c, and
  surface skin-friction coefficient vs x/c at alpha = 0, 10, and 15 degrees.
- Experimental data must be used carefully: 2D wind-tunnel experiments are
  difficult, especially near stall, and some provided curves are digitised
  and therefore approximate.

Downloaded files in `D:\AeroPnn\04_NASA_NACA0012_Validation`:

| File | What it is |
|---|---|
| `n0012points_superbig_clust_fix.dat` | Altered/sharp-trailing-edge NACA 0012 surface points used by the NASA case |
| `CLCD_Ladson_expdata.dat` | Ladson experimental lift/drag data, Re = 6 million, tripped transition, Mach 0.15 |
| `CP_Gregory_expdata.dat` | Gregory & O'Reilly upper-surface pressure data, Re = 2.88 million, digitised/approximate |
| `CP_Ladson.dat` | Ladson, Hill & Johnson pressure distributions at multiple Reynolds numbers/angles |
| `0012.abbottdata.cl.dat` | Digitised Abbott & von Doenhoff lift data, Re = 6 million, approximate |
| `0012.abbottdata.cd.dat` | Digitised Abbott & von Doenhoff drag data, Re = 6 million, approximate |
| `CL_Gregory_expdata.dat` | Digitised Gregory lift data, approximate |
| `0012.mccroskeydata.cl.dat` | McCroskey best-fit lift-slope line for Re = 6 million, Mach 0.15 |
| `n0012clcd_cfl3d_sa.dat` | NASA CFL3D SA-model lift/drag reference at alpha = 0, 10, 15 degrees |
| `n0012cp_cfl3d_sa.dat` | NASA CFL3D SA-model surface pressure reference |
| `n0012cf_cfl3d_sa.dat` | NASA CFL3D SA-model surface skin-friction reference |

Direct file links:

- https://tmbwg.github.io/turbmodels/NACA0012_grids/n0012points_superbig_clust_fix.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/CLCD_Ladson_expdata.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/CP_Gregory_expdata.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/CP_Ladson.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/0012.abbottdata.cl.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/0012.abbottdata.cd.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/CL_Gregory_expdata.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/0012.mccroskeydata.cl.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/n0012clcd_cfl3d_sa.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/n0012cp_cfl3d_sa.dat
- https://tmbwg.github.io/turbmodels/NACA0012_validation/n0012cf_cfl3d_sa.dat

Validation caution: AirfRANS is incompressible RANS over many NACA 4/5-digit
airfoils at Re 2–6 million and alpha -5 to 15 degrees. NASA NACA 0012 data
are a specific geometry and specific experimental/CFD conditions. A
comparison is meaningful only when geometry, alpha, Reynolds number, Mach
assumption, transition treatment, and coefficient definitions are matched
or the mismatch is explicitly reported as a limitation.

### D. UIUC Airfoil Coordinates Database — REQUIRED for geometry/demo inputs

- Database page:
  https://m-selig.ae.illinois.edu/ads/coord_database.html
- Official zip archive:
  https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip
- Save to:
  `D:\AeroPnn\03_Airfoil_Geometry_UIUC\coord_seligFmt.zip`

What it contains, per the UIUC page checked on 27 December 2026:

- Coordinates for approximately 1,684 airfoils, Version 2.0.
- Standard Selig `.dat` format: coordinate order starts at the upper-surface
  trailing edge, wraps around the leading edge, and continues to the
  lower-surface trailing edge.
- Zip archive was listed as last updated 22 December 2026.
- Some `.dat` files may contain comment lines beginning with `#`; the parser
  must handle them.

Use in AeroTwin:

- Plot/demo airfoil geometries.
- Test geometry preprocessing: normalisation, resampling, signed distance,
  surface normals, and angle-of-attack rotation.
- Select a small number of demo airfoils. Do not claim flow accuracy for a
  UIUC geometry unless flow labels or a validated solver/model evaluation
  exist for that geometry and condition.

### E. Ghia lid-driven cavity — OPTIONAL extension

- Downloaded transcription:
  `D:\AeroPnn\05_LidDrivenCavity_Ghia1982\ghia_et_al_1982_lid_driven_cavity.dat`
- File source used:
  https://raw.githubusercontent.com/barbagroup/PetIBM/master/examples/data/ghia_et_al_1982_lid_driven_cavity.dat
- Original paper: Ghia, Ghia & Shin, “High-Re solutions for incompressible
  flow using the Navier–Stokes equations and a multigrid method,” Journal of
  Computational Physics 48(3), 1982, 387–411.
  DOI: https://doi.org/10.1016/0021-9991(82)90058-4

Data-quality warning: the downloaded transcription contains the value
`-0.86636` for u at y = 0.4531, Re = 3200, which is inconsistent with the
neighbouring Reynolds-number trend and is treated in some later validation
work as a corrected-table issue. Do not use that cell blindly. For this
project, if the optional cavity check is done at all, use Re = 100 and/or
Re = 1000 first and document the table source and any correction.

## 5. Data that is NOT required now

Do not download these for the core submission unless the mentor explicitly
asks for a different scope:

- AirfRANS raw OpenFOAM archive — duplicate/heavier representation; only for
  CFD reruns.
- AirfRANS PyTorch Geometric archive in addition to preprocessed AirfRANS —
  choose one representation.
- PDEBench / very large generic PDE corpora — too broad and storage-heavy
  for a one-month airfoil PINN project.
- 3D wing/aircraft CFD datasets, ONERA M6, NASA Common Research Model,
  DrivAerNet, Ahmed-body data — different geometry/physics scope from the
  2D airfoil + cylinder-wake pack.
- Random Kaggle airfoil/CFD datasets with unclear solver, units, split, or
  licence — not “real accurate original data” for a company report.
- Weather/flight-sensor data — no aircraft, sensor, route, or digital-twin
  telemetry specification is given in the assignment letter. Inventing a
  telemetry stream would weaken the project. If the mentor expects a live
  digital-twin input, ask what asset/sensor variables and sampling rate they
  want.

## 6. Folder structure

```text
D:\AeroPnn\
  cylinder_nektar_wake.mat                  (already present)
  Unconfirmed 724538.crdownload             (old partial file; do not use)
  DATA_MANIFEST.md                          (this file)
  Dataset\
    Dataset\                                (extracted AirfRANS: manifest.json + 1,000 simulation folders)
  01_AirfRANS\
    README_HF_mirror.md                     (mirror readme only; dataset is in Dataset\Dataset)
  02_PINN_Benchmarks\
    burgers_shock.mat
    cylinder_nektar_t0_vorticity.mat
  03_Airfoil_Geometry_UIUC\
    coord_seligFmt.zip                      (downloaded and verified: 1,684 .dat files)
  04_NASA_NACA0012_Validation\
    11 NASA .dat files
  05_LidDrivenCavity_Ghia1982\
    ghia_et_al_1982_lid_driven_cavity.dat
  06_References\
    paper PDFs / notes                      (optional offline copies)
```

Keep raw downloads unchanged. Put cleaned/sampled arrays, train/test splits,
checkpoints, figures, and reports in separate project folders so every
result can be traced back to the original file and source link.

## 7. Verification checklist before modelling

1. AirfRANS:
   - Extracted folder verified on 27 Dec 2026 at
     `D:\AeroPnn\Dataset\Dataset`: `manifest.json` plus 1,000 simulation
     folders; sample simulation contains `_internal.vtu`,
     `_freestream.vtp`, and `_aerofoil.vtp`.
   - Confirm the official task split being used from `manifest.json`.
   - Load one simulation and record fields, units, point count, inlet
     velocity, Reynolds number, angle of attack, and airfoil name.
   - Check for NaN/infinite values and document point sampling.

2. Cylinder wake:
   - Load `cylinder_nektar_wake.mat` and record variable names/shapes.
   - Confirm spatial grid, time steps, velocity/pressure arrays, and units /
     nondimensionalisation from the original paper/repository.
   - Load `cylinder_nektar_t0_vorticity.mat` and record variables/shapes.

3. Burgers:
   - Load `burgers_shock.mat` and record x/t grids and solution shape.
   - Confirm equation, viscosity coefficient, initial condition, and
     boundary conditions used in the implementation.

4. NASA validation:
   - Parse each `.dat` file separately; headers/zones differ.
   - Record alpha, Reynolds number, Mach number, tripped/free transition,
     digitised-vs-tabulated status, and coefficient definitions.
   - Do not average incompatible experimental series into one “truth”.

5. UIUC geometry:
   - Confirm zip opens and count `.dat` files.
   - Parser handles `#` comments, first-line airfoil names, duplicate
     trailing-edge points, and coordinate ordering.
   - Plot at least NACA 0012 and one cambered airfoil as a sanity check.

6. Reproducibility:
   - Record download date, source URL, file size, and SHA-256 hash for every
     raw file used in final results.
   - Save random seeds, sampled simulation IDs, point-sampling counts,
     normalisation statistics from training data only, model configuration,
     loss weights, hardware, training time, and software versions.
   - Keep test data untouched during model/loss-weight selection.

## 8. Software required

Install in a dedicated Python virtual environment; do not install packages
into the dataset folders.

Core:

- Python 3.11 or 3.12 (confirm compatibility with the chosen PyTorch build)
- PyTorch
- NumPy
- SciPy
- pandas
- Matplotlib
- scikit-learn
- tqdm
- JupyterLab or VS Code notebooks

AirfRANS / mesh fields:

- `airfrans` Python library
- PyVista
- meshio, if needed for `.vtu` / `.vtp` handling outside PyVista

Demo/report:

- Streamlit or Gradio for a local demo, if a UI demo is expected
- PowerPoint/LibreOffice Impress for PPT
- Git for version control

Before training, record laptop CPU, GPU model/VRAM if any, RAM, free disk
space on D:, Python version, PyTorch version, and whether CUDA is available.
AirfRANS point clouds are large; batch by simulation and sample points
instead of loading all simulations into memory at once.

## 9. Evaluation plan

Report at least:

- Data EDA: simulation count, airfoil/Re/alpha distributions, field ranges,
  missing/NaN checks, and example flow-field plots.
- Baselines: data-only MLP/surrogate vs PINN with physics loss, using the
  same split and comparable capacity/training budget.
- Field metrics: RMSE, MAE, and relative L2 error for u, v, pressure, and
  turbulent viscosity on held-out simulations.
- Physics metrics: continuity residual and momentum-residual statistics on
  held-out collocation points; state the exact residual equations and
  approximations.
- Surface/engineering metrics where calculable: Cp curve error and
  lift/drag coefficient error, with integration method documented.
- Generalisation: official AirfRANS full/scarce task first; Reynolds or
  angle-of-attack extrapolation only if time and compute permit.
- Cylinder wake: velocity/pressure error, vorticity/contour comparison, and
  Navier–Stokes residual; identify whether the task is forward, inverse, or
  data-assimilation style.
- Burgers: solution error vs reference grid and residual loss behaviour.
- NASA validation: Cp/Cl/Cd comparison plots with condition mismatches and
  digitisation uncertainty stated.
- Efficiency: inference time per simulation/field on the recorded hardware.
  Do not claim a CFD speedup unless the CFD runtime basis is measured or
  cited for the same case.

## 10. Questions to confirm with mentor/HR

Send these before finalising scope, because the letter does not specify them:

1. Is the expected AeroTwin output an airfoil flow-field surrogate, a
   cylinder-wake PINN, a general PINN demo, or a live digital-twin dashboard?
2. Are public datasets such as AirfRANS, Raissi PINN data, NASA TMR data,
   and UIUC coordinates approved, or will the company provide proprietary
   data?
3. What exact deliverable format is required: GitHub repository, zip file,
   report template, PPT slide limit, demo video, or live demonstration?
4. What evaluation rubric and minimum accuracy/physics-residual criteria
   will be used?
5. Is GPU/cloud compute available, or must training run only on a personal
   laptop?
6. What is the exact submission date/time, submission portal/email, mentor
   name, and progress-update frequency?
7. What is the company policy on AI-tool assistance and disclosure for code,
   report, and PPT preparation?

## 11. Immediate next steps

1. Record hardware/software versions and free D: space.
2. Load and inspect one file from each dataset; write shapes, fields, units,
   and plots in an EDA notebook. AirfRANS root on this PC is
   `D:\AeroPnn\Dataset\Dataset` (contains `manifest.json`).
3. Implement and verify the Burgers PINN first, then cylinder wake, then a
   small AirfRANS subset. Scale AirfRANS only after residuals and metrics
   are correct on the subset.
4. Keep a daily progress log for the mentor: data used, experiment, result,
   blocker, next step. The letter end date is 5 January 2027, so report/PPT
   drafting must run in parallel with modelling, not after it.
