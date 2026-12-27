"use client";

import React from "react";

export default function DocumentationPage() {
  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6 text-sm text-slate-300 leading-relaxed">
      <div>
        <h1 className="text-2xl font-bold text-white">AeroTwin Scientific &amp; Technical Documentation</h1>
        <p className="text-xs text-slate-400 mt-1">
          Governing equations, coordinate conventions, dataset provenance, and surrogate limitations
        </p>
      </div>

      <section className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-3">
        <h2 className="text-base font-semibold text-cyan-300">1. Governing Physical Equations</h2>
        <div className="space-y-2 text-xs font-mono bg-slate-950 p-4 rounded border border-slate-800">
          <div>
            <span className="text-cyan-400">[Module A — 1D Burgers]</span> u_t + u * u_x - (0.01 / pi) * u_xx = 0
          </div>
          <div>
            <span className="text-cyan-400">[Module B — 2D Unsteady NS]</span> u_x + v_y = 0 ; u_t + u*u_x + v*u_y + p_x/rho - nu*(u_xx + u_yy) = 0
          </div>
          <div>
            <span className="text-cyan-400">[Module C — Steady Effective-Viscosity RANS]</span> u_x + v_y = 0 ; (u.grad)u + grad(p/rho) - div((nu + nu_t)*(grad(u) + grad(u)^T)) = 0
          </div>
          <div>
            <span className="text-cyan-400">[Module D — Lid-Driven Cavity]</span> Steady 2D incompressible NS on [0,1]^2 compared to Ghia et al. (1982)
          </div>
        </div>
      </section>

      <section className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-2">
        <h2 className="text-base font-semibold text-cyan-300">2. AirfRANS Conventions &amp; Force Integration</h2>
        <p className="text-xs text-slate-300">
          In the AirfRANS dataset, pressure <code className="text-cyan-300">p</code> is kinematic pressure{" "}
          <code className="text-cyan-300">P / rho</code> (m²/s²), <code className="text-cyan-300">implicit_distance</code>{" "}
          is negative outside the airfoil, and raw <code className="text-cyan-300">aerofoil.vtp</code> Normals point
          inward. AeroTwin normalizes all surface normals to outward unit vectors and integrates{" "}
          <code className="text-cyan-300">F_p / rho = -oint p * n_out ds</code> to obtain lift coefficient{" "}
          <code className="text-cyan-300">Cl</code> and pressure drag <code className="text-cyan-300">Cd_p</code>.
        </p>
      </section>

      <section className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-2">
        <h2 className="text-base font-semibold text-cyan-300">3. Honest Scientific Limitations</h2>
        <ul className="list-disc pl-5 text-xs space-y-1.5 text-slate-300">
          <li>
            AirfRANS preprocessed VTU files store kinematic eddy viscosity <code className="text-cyan-300">nut</code> but
            not k-omega SST transport fields (<code className="text-cyan-300">k</code>,{" "}
            <code className="text-cyan-300">omega</code>), so the surrogate is a partially physics-informed
            effective-viscosity steady RANS model.
          </li>
          <li>
            Because wall shear stress is not output directly, predicted <code className="text-cyan-300">Cd_p</code>{" "}
            represents pressure drag only and is systematically lower than NASA total drag (which includes skin friction).
          </li>
          <li>
            UIUC geometries outside NACA 4/5-digit series, Reynolds numbers outside 2M–6M, and AoA outside [-5°, 15°]
            are flagged as out-of-distribution (OOD).
          </li>
        </ul>
      </section>
    </div>
  );
}
