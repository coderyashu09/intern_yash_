"use client";

import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function CavityLabPage() {
  const [reKey, setReKey] = useState("100");
  const { data } = useQuery({
    queryKey: ["ghia-cavity"],
    queryFn: () => apiFetch("/api/v1/validation/ghia-cavity"),
  });

  const pinnRes = data?.pinn_evaluation?.results?.[reKey];

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Module D: Lid-Driven Cavity Benchmark</h1>
          <p className="text-xs text-slate-400">
            2D steady incompressible Navier-Stokes on [0, 1]² compared against Ghia et al. (1982) numerical multigrid tables (not wind-tunnel data).
          </p>
        </div>
        <select
          value={reKey}
          onChange={(e) => setReKey(e.target.value)}
          className="px-3 py-2 rounded bg-slate-900 border border-slate-700 text-xs text-white font-mono"
        >
          <option value="100">Reynolds = 100</option>
          <option value="1000">Reynolds = 1000</option>
        </select>
      </div>

      {pinnRes ? (
        <>
          <div className="grid sm:grid-cols-3 gap-4 text-xs">
            <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
              <div className="text-slate-400">u(0.5, y) Centerline RMSE vs Ghia</div>
              <div className="text-xl font-bold font-mono text-cyan-300">
                {pinnRes.u_centerline_rmse_vs_ghia.toFixed(4)}
              </div>
            </div>
            <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
              <div className="text-slate-400">v(x, 0.5) Centerline RMSE vs Ghia</div>
              <div className="text-xl font-bold font-mono text-emerald-400">
                {pinnRes.v_centerline_rmse_vs_ghia.toFixed(4)}
              </div>
            </div>
            <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
              <div className="text-slate-400">Training Time (GPU)</div>
              <div className="text-xl font-bold font-mono text-white">{pinnRes.train_seconds} s</div>
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-5">
            <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
              <h3 className="text-sm font-semibold text-white mb-2">Vertical Centerline u(0.5, y)</h3>
              <PlotlyChart
                data={[
                  {
                    x: pinnRes.u_ghia,
                    y: pinnRes.y_ref,
                    mode: "markers",
                    name: "Ghia et al. (1982)",
                    marker: { color: "#f59e0b", size: 7 },
                  },
                  {
                    x: pinnRes.u_pred,
                    y: pinnRes.y_ref,
                    mode: "lines",
                    name: "AeroTwin Cavity PINN",
                    line: { color: "#22d3ee", width: 2.5 },
                  },
                ]}
                layout={{ xaxis: { title: "u" }, yaxis: { title: "y" } }}
                className="w-full h-72"
              />
            </div>

            <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
              <h3 className="text-sm font-semibold text-white mb-2">Horizontal Centerline v(x, 0.5)</h3>
              <PlotlyChart
                data={[
                  {
                    x: pinnRes.x_ref,
                    y: pinnRes.v_ghia,
                    mode: "markers",
                    name: "Ghia et al. (1982)",
                    marker: { color: "#f59e0b", size: 7 },
                  },
                  {
                    x: pinnRes.x_ref,
                    y: pinnRes.v_pred,
                    mode: "lines",
                    name: "AeroTwin Cavity PINN",
                    line: { color: "#10b981", width: 2.5 },
                  },
                ]}
                layout={{ xaxis: { title: "x" }, yaxis: { title: "v" } }}
                className="w-full h-72"
              />
            </div>
          </div>
        </>
      ) : (
        <div className="p-6 rounded border border-slate-800 bg-[#0b1224] text-xs text-slate-400">
          Cavity evaluation data loading...
        </div>
      )}
    </div>
  );
}
