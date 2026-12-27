# AeroTwin — Dataset Provenance, Integrity & Licensing

Audited UTC: `2026-12-27T07:09:02.420997+00:00`

All original datasets are stored under `D:\AeroPnn` and treated as strictly read-only.

## 1. AirfRANS (Core Aerodynamic Steady RANS Dataset)
- **Source**: Bonnet et al., *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions*, NeurIPS 2022 Datasets and Benchmarks Track (arXiv:2212.07564).
- **License**: ODbL-1.0 (Open Database License).
- **Manifest SHA-256**: `3d1320005bcf3d94df80df2bf8338dd6ce6d394c6beafa14849b4ce1de7def13`
- **Verified Simulations**: 1000 / 1000 complete (`_internal.vtu`, `_aerofoil.vtp`, `_freestream.vtp`), total 14.001 GiB.
- **Official Splits**: `full_train`=800, `full_test`=200, `scarce_train`=200, `reynolds_train`=504, `reynolds_test`=496, `aoa_train`=804, `aoa_test`=196.
- **Units & Conventions**: Velocity `U` (m/s), kinematic pressure `p = P/rho` (m^2/s^2), turbulent kinematic viscosity `nut` (m^2/s), `implicit_distance` (m, negative outside airfoil). Air kinematic viscosity `nu = 1.562e-5 m^2/s`, chord `c = 1.0 m`.

## 2. Raissi et al. PINN Benchmarks
- **Source**: Raissi, Perdikaris & Karniadakis (2019), *Physics-informed neural networks*, J. Comput. Phys. 378:686-707 (arXiv:1711.10561 / 1711.10566).
- **Code/Data Provenance**: Original `.mat` benchmark data from `maziarraissi/PINNs` (MIT License); all AeroTwin PINN implementations are written independently.
- **Burgers (`burgers_shock.mat`)**: 207944 bytes, SHA-256 `f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf`.
- **Cylinder Wake (`cylinder_nektar_wake.mat`)**: 24081984 bytes, SHA-256 `99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0`.
- **Cylinder t=0 Vorticity (`cylinder_nektar_t0_vorticity.mat`)**: 1073687 bytes, SHA-256 `f7de5b15317b677cceaeae1fd85170b217b9e7ca2caa800c7f87bd4f4e796769`.

## 3. NASA Turbulence Modeling Resource — NACA 0012 Validation
- **Source**: NASA Langley Turbulence Modeling Resource (`https://tmbwg.github.io/turbmodels/naca0012_val.html`, US Government work / public domain).
- **Contents**: Experimental wind-tunnel measurements (Ladson TM 4074, Gregory & O'Reilly R&M 3726, Abbott & von Doenhoff, McCroskey AGARD CP-429) and NASA CFL3D Spalart-Allmaras CFD reference curves.
- **Files Verified**: 11 files (921690 bytes), aggregate SHA-256 `6ddb658c153b7b9e80b68962a84c8840f8627500433f6b397c91a0e41c65cc56`.
- **Scientific Caution**: Operating conditions (Mach 0.15/0.30, Re 2.88M/6.0M, tripped vs free transition, sharp TE vs blunt TE) must match before quantitative comparison.

## 4. UIUC Airfoil Coordinates Database
- **Source**: University of Illinois Urbana-Champaign Applied Aerodynamics Group (`https://m-selig.ae.illinois.edu/ads/coord_database.html`).
- **Files Verified**: 1684 `.dat` files (2581806 bytes), aggregate SHA-256 `9c775cc982e712680db76c5e47c68da8bcd4bb60df955ef158ca8ca238edef8b`.
- **Scientific Caution**: Geometry coordinates only; no CFD ground-truth labels are included.

## 5. Ghia et al. (1982) Lid-Driven Cavity Benchmark
- **Source**: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3):387-411 (numerical finite-difference multigrid reference, NOT wind-tunnel experimental data).
- **File**: 2017 bytes, SHA-256 `d575b8c4af5839dec1390b7037d4d2e7bbe42b9add8540aa128e1a31b3ef0298`.
- **Known Transcription Note**: The raw transcription contains an anomalous entry `-0.86636` at `y=0.4531, Re=3200`; Re=100, 400, 1000 profiles are unaffected and used for primary validation.
