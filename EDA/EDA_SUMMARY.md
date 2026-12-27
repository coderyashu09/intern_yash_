# AeroTwin EDA — first data check

Date: 27 December 2026
Data root on Yash's PC: `D:\AeroPnn`

## AirfRANS

- Extracted dataset: `D:\AeroPnn\Dataset\Dataset`
- Verified: **1,000 unique simulations** in `manifest.json`.
- Official splits in manifest:
  - full_train 800, full_test 200
  - scarce_train 200 (same full_test)
  - reynolds_train 504, reynolds_test 496
  - aoa_train 804, aoa_test 196
- Inlet velocity: 31.283–93.592 m/s, mean 62.19 m/s.
- Angle of attack: -4.94° to 14.926°, mean 4.53°.
- Approximate Reynolds number using nu = 1.562e-5 m2/s and chord 1 m:
  2.00–5.99 million, mean about 3.98 million. This matches the documented
  2–6 million range.
- Airfoil series from name parameters: 489 simulations with 3 NACA
  parameters (4-digit series), 511 with 4 parameters (5-digit series).
- Reynolds extrapolation split check: train inlet velocity
  46.842–77.949 m/s (Re approx 3.00–4.99 million), test outside that range.
- AoA extrapolation split check: train AoA -2.484° to 12.451°, test includes
  angles outside that range.

Simulation name decoding, per AirfRANS documentation:
`airFoil2D_SST_<inlet velocity m/s>_<angle of attack deg>_<NACA parameters>`

Sample simulation checked:
`airFoil2D_SST_36.622_11.319_3.941_5.424_1.0_16.283`
- Inlet velocity 36.622 m/s, AoA 11.319°, 5-digit NACA parameters
  (3.941, 5.424, 1.0, 16.283).
- Internal mesh: 181,794 points, 180,526 cells.
- Aerofoil surface: 1,025 points. Freestream patch: 1,735 points.
- Internal fields: `U` velocity, `p` pressure (kinematic pressure,
  p/rho, m2/s2 in the AirfRANS loader convention), `nut` turbulent
  kinematic viscosity, `implicit_distance` (sdf in loader is its negative).
- No NaN or infinite values in the checked sample fields.
- Speed range in sample: 0–71.92 m/s. Pressure range: -1943.7 to 671.1.
  nut range: 0–0.02677.
- Aerofoil surface velocity is exactly 0 (no-slip check passed) and
  surface nut is 0.
- Plot `airfrans_sample_fields.png` shows the expected physics pattern:
  faster flow and low pressure over the upper surface, slower/high-pressure
  flow below, and turbulent viscosity concentrated in the wake.

Important modelling note: one simulation already has about 182k points.
Do not load all 1,000 simulations into memory at once. Sample points per
simulation and batch by simulation.

## Burgers shock

- `x`: shape (256, 1), range -1 to 1.
- `t`: shape (100, 1), range 0 to 0.99.
- `usol`: shape (256, 100), range about -1 to 1, no NaN/inf.
- Plot: `burgers_solution.png`.

## Cylinder wake

- `X_star`: shape (5000, 2) spatial points.
- `t`: shape (200, 1), range 0 to 19.9.
- `U_star`: shape (5000, 2, 200) velocity components over time.
- `p_star`: shape (5000, 200) pressure over time.
- No NaN/inf in checked arrays.
- Velocity range about -0.624 to 1.323; pressure range about -0.536 to 0.072.
- Last-snapshot plot `cylinder_wake_snapshot.png` shows the alternating
  wake pattern expected behind a cylinder.
- Companion `cylinder_nektar_t0_vorticity.mat` contains `w`, `x`, `y`
  arrays of length 49,852, plus `modes`=10 and `nel`=412.

## UIUC airfoil coordinates

- Zip verified: 1,684 `.dat` files, zip test passed.
- Sample `coord_seligFmt/n0012.dat`: 131 coordinate points,
  x range 0–1, y range -0.0600172 to 0.0600172, as expected for a
  12%-thick symmetric airfoil.
- Plot: `uiuc_sample_airfoil.png`.

## NASA NACA 0012 validation spot check

- Ladson experimental file: Re = 6 million, Mach 0.15, transition tripped,
  three grit zones, alpha about -4° to 19.3°, with cl and cd columns.
  Lift rises to about 1.61–1.63 near 17° and then drops at 18°+ (stall),
  while drag rises sharply.
- CFL3D SA reference: alpha 0° cl approx 0, cd 0.00819;
  alpha 10° cl 1.0909, cd 0.01231; alpha 15° cl 1.5461, cd 0.02124.
- These are validation references under specific conditions, not training
  data to merge blindly with AirfRANS.

## Conclusion of first EDA

All core datasets load correctly, shapes and ranges match their documented
physics, and no NaN/inf values were found in the checked sample arrays.
The main practical constraints are AirfRANS point-cloud size per simulation
and the need to use official splits, correct pressure convention, and
matched conditions for NASA validation.

Next modelling step: Burgers PINN sanity check first, then cylinder wake,
then a small AirfRANS subset with point sampling before scaling up.
