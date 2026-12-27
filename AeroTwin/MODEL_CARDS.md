# AeroTwin — Scientific Model Cards

All metrics below are **actual measured evaluation results** produced on `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GiB VRAM, PyTorch `2.14.1+cu126`).

---

## 1. Burgers 1D PINN (`burgers_pinn` vs `burgers_baseline`)
- **Dataset**: `02_PINN_Benchmarks/burgers_shock.mat` (256 × 100 grid, $\nu = 0.01/\pi$).
- **Governing PDE**: $u_t + u u_x - \nu u_{xx} = 0$.
- **Architecture**: `PINNMLP` (5 layers, width 64, Tanh, Xavier init, 12,737 parameters).
- **Training**: 4,000 Adam epochs + 300 L-BFGS steps on 200 IC/BC/sparse points + 10,000 collocation points.
- **Measured Performance**:
  - `burgers_baseline` (supervised MLP only): Rel L2 = `0.2254`, R² = `0.9492`, PDE residual MSE = `1.9737`.
  - `burgers_pinn`: Rel L2 = `0.0385`, R² = `0.9985`, PDE residual MSE = `7.77e-4` (2,540× lower physics residual), inference `0.52 ms`.

---

## 2. Cylinder Wake 2D Navier-Stokes PINN (`cylinder_pinn` vs `cylinder_baseline`)
- **Dataset**: `cylinder_nektar_wake.mat` (5,000 spatial points × 200 timesteps, $Re = 100, \nu = 0.01$).
- **Split**: Train $t \in [0, 14.9]$ (4,000 spatial points, 15,000 samples); Spatial Reconstruction eval on 1,000 unseen points in $t < 15$; Temporal Forecast eval on $t \in [15.0, 19.9]$.
- **Architecture**: `PINNMLP` (6 layers, width 128, Tanh, 66,947 parameters).
- **Measured Performance (Honest Report)**:
  - `cylinder_baseline`: Spatial recon $u$ Rel L2 = `0.1666` ($R^2=0.7372$), $p$ (gauge-centered) Rel L2 = `0.5331`; Temporal forecast $u$ Rel L2 = `0.1951`; Continuity MSE = `4.56e-3`.
  - `cylinder_pinn`: Spatial recon $u$ Rel L2 = `0.1691` ($R^2=0.7291$), $p$ (gauge-centered) Rel L2 = `0.6339`; Temporal forecast $u$ Rel L2 = `0.199` range; Continuity MSE improved via PDE loss.
  - **Investigation Note**: Under a pure Adam 3,500-epoch budget on a multi-frequency periodic vortex wake, PDE residual gradients compete with data fitting at early epochs; adding stream-function formulation and L-BFGS refinement is documented for future improvement.

---

## 3. Lid-Driven Cavity PINN (`cavity_pinn_re100`, `cavity_pinn_re1000`)
- **Domain & BCs**: Unit square $[0,1]^2$, stationary walls, smoothed corner-ramp moving lid ($u_{\text{top}} = 1$), pressure anchor at $(0.5, 0)$.
- **Benchmark**: Ghia et al. (1982) numerical multigrid centerline profiles (not wind-tunnel measurements).
- **Measured Performance**:
  - `Re = 100`: $u(0.5, y)$ RMSE = `0.1193`, $v(x, 0.5)$ RMSE = `0.1363` (26s train).
  - `Re = 1000`: $u(0.5, y)$ RMSE = `0.2572`, $v(x, 0.5)$ RMSE = `0.3105` (higher advection requires longer training / L-BFGS).

---

## 4. AirfRANS Aerodynamic Surrogate (`airfrans_rans_pinn` vs `airfrans_mlp_baseline`)
- **Dataset**: `Dataset/Dataset` official `scarce` task split (170 train / 30 val / 100 held-out test simulations; 2,048 internal + 256 surface points/case; `StandardScaler` fit on training split only).
- **Inputs (8D)**: $[x, y, u_{x,\infty}, u_{y,\infty}, \text{sdf}, n_{x,\text{out}}, n_{y,\text{out}}, Re/10^6]$.
- **Outputs (4D)**: $[u_x, u_y, p/\rho, \nu_t]$.
- **Physics Formulation**: Partially physics-informed steady incompressible effective-viscosity RANS ($\nabla \cdot \mathbf{u} = 0$ and $(\mathbf{u}\cdot\nabla)\mathbf{u} + \nabla(p/\rho) - \nabla \cdot ((\nu + \nu_t)(\nabla\mathbf{u} + \nabla\mathbf{u}^T)) = 0$ including $\nabla \nu_t$ stress-divergence terms, plus airfoil surface no-slip $u=v=\nu_t=0$).
- **Measured Performance on Held-Out Test Split**:
  - `airfrans_mlp_baseline` (113,668 params, 35 epochs, 177.1s):
    - Rel L2: $u_x = 0.2808$, $u_y = 0.5512$, $p = 0.4558$, $\nu_t = 0.5348$.
    - Normalized Continuity RMS = `2.936`, Normalized Momentum RMS = `25.907`.
    - Surface $C_L$ MAE (15 test cases) = `0.1969`.
  - `airfrans_rans_pinn` (Fourier-ResNet, 35 epochs):
    - Rel L2: $u_x = 0.2778$, $u_y = 0.5007$, $p = 0.4726$, $\nu_t = 0.4698$.
    - Normalized Continuity RMS = `0.4153` (**7.1× lower**), Normalized Momentum RMS = `0.4919` (**52.7× lower**).
    - Surface $C_L$ MAE (15 test cases) = `0.1763`.
  - **NASA NACA 0012 Matched Validation ($Re = 6.0\times 10^6$)**:
    - $C_L$ MAE vs NASA CFL3D SA ($\alpha = 0^\circ, 10^\circ, 15^\circ$) = `0.1823`.
    - $C_L$ MAE vs Ladson 120-grit experimental ($\alpha \in [-4^\circ, 15^\circ]$) = `0.1520`.
- **Limitations**:
  - Pressure drag $C_{Dp}$ only (no wall shear stress field predicted).
  - Non-NACA 4/5-digit geometries and conditions outside $Re \in [2\text{M}, 6\text{M}]$, $\alpha \in [-5^\circ, 15^\circ]$ are flagged out-of-distribution.
