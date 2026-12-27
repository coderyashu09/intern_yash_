"use client";

import React from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertCircle } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function NasaValidationPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["nasa-validation"],
    queryFn: () => apiFetch("/api/v1/validation/nasa"),
  });

  if (isLoading) {
    return <div className="p-6 text-xs text-slate-400">Loading NASA NACA 0012 validation comparison...</div>;
  }
  if (error || !data?.series) {
    return (
      <div className="p-6 text-xs text-amber-300">
        NASA validation data pending AirfRANS model training completion ({(error as any)?.message || "Model not ready"}).
      </div>
    );
  }

  const s = data.series;
  const qm = data.quantitative_metrics;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Module E: NASA NACA 0012 Validation Center</h1>
        <p className="text-xs text-slate-400">
          Condition-matched comparison of {data.model_name} against Ladson (TM 4074), McCroskey (AGARD CP-429), and NASA CFL3D Spalart-Allmaras at Re = 6.0×10⁶
        </p>
      </div>

      <div className="grid sm:grid-cols-3 gap-4 text-xs">
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">Cl MAE vs NASA CFL3D SA (0°, 10°, 15°)</div>
          <div className="text-xl font-bold font-mono text-cyan-300">{qm.cl_mae_vs_cfl3d_sa_0_10_15}</div>
        </div>
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">Cl MAE vs Ladson 120-grit (-4° to 15°)</div>
          <div className="text-xl font-bold font-mono text-emerald-400">
            {qm.cl_mae_vs_ladson_120grit_in_range}
          </div>
        </div>
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">Matched Reynolds / Mach</div>
          <div className="text-sm font-mono text-white mt-1">Re = 6.0×10⁶ | Incompressible (M≤0.15)</div>
        </div>
      </div>

      <div className="p-4 rounded-lg border border-amber-500/30 bg-amber-500/10 text-xs text-amber-200 space-y-1">
        <div className="font-semibold flex items-center gap-1.5">
          <AlertCircle size={14} /> Condition Mismatches &amp; Scientific Limitations
        </div>
        {data.condition_mismatches_and_limitations.map((line: string, i: number) => (
          <div key={i}>• {line}</div>
        ))}
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h3 className="text-sm font-semibold text-white mb-2">Lift Coefficient (Cl vs Alpha)</h3>
          <PlotlyChart
            data={[
              {
                x: s.ladson_120grit.alpha,
                y: s.ladson_120grit.cl,
                mode: "markers",
                name: "Ladson Exp (120 grit, Re=6M)",
                marker: { color: "#f59e0b", size: 6 },
              },
              {
                x: s.cfl3d_sa.alpha,
                y: s.cfl3d_sa.cl,
                mode: "markers",
                name: "NASA CFL3D SA (Re=6M, M=0.15)",
                marker: { color: "#10b981", size: 9, symbol: "square" },
              },
              {
                x: s.mccroskey_fit.alpha,
                y: s.mccroskey_fit.cl,
                mode: "lines",
                name: "McCroskey Linear Fit",
                line: { color: "#94a3b8", dash: "dot" },
              },
              {
                x: s.aerotwin.alpha,
                y: s.aerotwin.cl,
                mode: "lines+markers",
                name: `AeroTwin (${data.model_name})`,
                line: { color: "#22d3ee", width: 2.5 },
              },
            ]}
            layout={{ xaxis: { title: "Angle of Attack (deg)" }, yaxis: { title: "Cl" } }}
            className="w-full h-80"
          />
        </div>

        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h3 className="text-sm font-semibold text-white mb-2">
            Surface Pressure Coefficient Cp at alpha = 10° (Re = 6M)
          </h3>
          <PlotlyChart
            data={[
              {
                x: s.cp_alpha10_cfl3d.x,
                y: s.cp_alpha10_cfl3d.cp,
                mode: "lines",
                name: "NASA CFL3D SA",
                line: { color: "#10b981", width: 2 },
              },
              {
                x: s.cp_alpha10_aerotwin.x,
                y: s.cp_alpha10_aerotwin.cp_pred,
                mode: "lines",
                name: "AeroTwin Surrogate",
                line: { color: "#22d3ee", width: 2, dash: "dash" },
              },
            ]}
            layout={{
              xaxis: { title: "x / c" },
              yaxis: { title: "Cp (inverted)", autorange: "reversed" },
            }}
            className="w-full h-80"
          />
        </div>
      </div>

      <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
        <h3 className="text-sm font-semibold text-white mb-2">
          Drag Comparison (AeroTwin Pressure-Only Cd_p vs NASA Total Cd)
        </h3>
        <PlotlyChart
          data={[
            {
              x: s.ladson_120grit.alpha,
              y: s.ladson_120grit.cd_total,
              mode: "markers",
              name: "Ladson Total Cd (Viscous + Pressure)",
              marker: { color: "#f59e0b", size: 6 },
            },
            {
              x: s.cfl3d_sa.alpha,
              y: s.cfl3d_sa.cd_total,
              mode: "markers",
              name: "NASA CFL3D Total Cd",
              marker: { color: "#10b981", size: 9, symbol: "square" },
            },
            {
              x: s.aerotwin.alpha,
              y: s.aerotwin.cd_p,
              mode: "lines+markers",
              name: "AeroTwin Pressure Drag Cd_p only",
              line: { color: "#38bdf8", width: 2 },
            },
          ]}
          layout={{
            xaxis: { title: "Angle of Attack (deg)" },
            yaxis: { title: "Drag Coefficient", range: [0, 0.06] },
          }}
          className="w-full h-72"
        />
      </div>
    </div>
  );
}
