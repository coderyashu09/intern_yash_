"use client";

import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function BurgersLabPage() {
  const [modelName, setModelName] = useState("burgers_pinn");

  const { data: fieldData, isLoading } = useQuery({
    queryKey: ["burgers-field", modelName],
    queryFn: () => apiFetch(`/api/v1/simulations/burgers?model_name=${encodeURIComponent(modelName)}`),
  });

  const { data: evalData } = useQuery({
    queryKey: ["eval-summary"],
    queryFn: () => apiFetch("/api/v1/evaluation/summary"),
  });

  const bm = evalData?.burgers;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Module A: 1D Viscous Burgers Equation PINN Lab</h1>
          <p className="text-xs text-slate-400 font-mono">
            PDE: u_t + u * u_x - (0.01 / pi) * u_xx = 0 | x in [-1, 1], t in [0, 0.99]
          </p>
        </div>
        <select
          value={modelName}
          onChange={(e) => setModelName(e.target.value)}
          className="px-3 py-2 rounded bg-slate-900 border border-slate-700 text-xs text-white"
        >
          <option value="burgers_pinn">Burgers PINN (PDE + L-BFGS)</option>
          <option value="burgers_baseline">Supervised MLP Baseline</option>
        </select>
      </div>

      {bm?.baseline && bm?.pinn && (
        <div className="grid sm:grid-cols-4 gap-4 text-xs">
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <div className="text-slate-400">PINN Relative L2 Error</div>
            <div className="text-xl font-bold font-mono text-emerald-400">
              {bm.pinn.rel_l2.toFixed(4)}
            </div>
            <div className="text-[11px] text-slate-500">Baseline: {bm.baseline.rel_l2.toFixed(4)}</div>
          </div>
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <div className="text-slate-400">PINN R² Score</div>
            <div className="text-xl font-bold font-mono text-cyan-300">{bm.pinn.r2.toFixed(5)}</div>
            <div className="text-[11px] text-slate-500">Baseline: {bm.baseline.r2.toFixed(5)}</div>
          </div>
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <div className="text-slate-400">PDE Residual MSE</div>
            <div className="text-xl font-bold font-mono text-white">
              {bm.pinn.pde_residual_mse.toExponential(2)}
            </div>
            <div className="text-[11px] text-slate-500">
              Baseline: {bm.baseline.pde_residual_mse.toExponential(2)}
            </div>
          </div>
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <div className="text-slate-400">Inference Time (25.6k pts)</div>
            <div className="text-xl font-bold font-mono text-white">{bm.pinn.inference_ms} ms</div>
            <div className="text-[11px] text-slate-500">Params: {bm.pinn.param_count}</div>
          </div>
        </div>
      )}

      {isLoading || !fieldData ? (
        <div className="h-80 rounded-lg border border-slate-800 bg-[#0b1224] flex items-center justify-center text-xs text-slate-400">
          Loading Burgers space-time solution...
        </div>
      ) : (
        <div className="grid lg:grid-cols-2 gap-5">
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">Predicted u(x, t) — {modelName}</h3>
            <PlotlyChart
              data={[
                {
                  z: fieldData.u_pred,
                  x: fieldData.t,
                  y: fieldData.x,
                  type: "heatmap",
                  colorscale: "RdBu",
                  zmin: -1,
                  zmax: 1,
                },
              ]}
              layout={{ xaxis: { title: "t" }, yaxis: { title: "x" } }}
              className="w-full h-72"
            />
          </div>
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">Absolute Error |u_pred - u_exact|</h3>
            <PlotlyChart
              data={[
                {
                  z: fieldData.abs_error,
                  x: fieldData.t,
                  y: fieldData.x,
                  type: "heatmap",
                  colorscale: "Inferno",
                },
              ]}
              layout={{ xaxis: { title: "t" }, yaxis: { title: "x" } }}
              className="w-full h-72"
            />
          </div>
        </div>
      )}
    </div>
  );
}
