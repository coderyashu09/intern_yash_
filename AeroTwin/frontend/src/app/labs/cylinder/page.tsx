"use client";

import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function CylinderWakeLabPage() {
  const [tIdx, setTIdx] = useState(100);
  const [playing, setPlaying] = useState(false);
  const [modelName, setModelName] = useState("cylinder_pinn");
  const [field, setField] = useState<"u_pred" | "v_pred" | "p_pred_centered" | "vorticity_pred">("vorticity_pred");

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      setTIdx((prev) => (prev + 5 >= 200 ? 0 : prev + 5));
    }, 900);
    return () => clearInterval(timer);
  }, [playing]);

  const { data: snap } = useQuery({
    queryKey: ["cylinder-snap", tIdx, modelName],
    queryFn: () => apiFetch(`/api/v1/simulations/cylinder?t_index=${tIdx}&model_name=${encodeURIComponent(modelName)}`),
  });

  const { data: evalData } = useQuery({
    queryKey: ["eval-summary"],
    queryFn: () => apiFetch("/api/v1/evaluation/summary"),
  });

  const cyl = evalData?.cylinder;

  // Reshape 5000 points into (50, 100) grid
  const reshapeGrid = (flat: number[] | undefined) => {
    if (!flat || flat.length !== 5000) return [];
    const rows: number[][] = [];
    for (let j = 0; j < 50; j++) {
      rows.push(flat.slice(j * 100, (j + 1) * 100));
    }
    return rows;
  };

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Module B: 2D Unsteady Cylinder Wake PINN Lab</h1>
          <p className="text-xs text-slate-400 font-mono">
            Incompressible Navier-Stokes (Re=100, nu=0.01) | Train t in [0, 14.9] | Temporal Forecast t in [15.0, 19.9]
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="px-3 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-white"
          >
            <option value="cylinder_pinn">Navier-Stokes PINN</option>
            <option value="cylinder_baseline">Conventional ANN Baseline</option>
          </select>
          <select
            value={field}
            onChange={(e) => setField(e.target.value as any)}
            className="px-3 py-1.5 rounded bg-slate-900 border border-slate-700 text-xs text-white"
          >
            <option value="vorticity_pred">Derived Vorticity (v_x - u_y)</option>
            <option value="u_pred">Horizontal Velocity u</option>
            <option value="v_pred">Vertical Velocity v</option>
            <option value="p_pred_centered">Gauge-Centered Pressure p</option>
          </select>
        </div>
      </div>

      {/* Time slider */}
      <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224] flex flex-wrap items-center gap-4">
        <button
          onClick={() => setPlaying(!playing)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-cyan-500 text-slate-950 font-semibold text-xs"
        >
          {playing ? <Pause size={13} /> : <Play size={13} />} {playing ? "Pause" : "Animate Vortex"}
        </button>
        <input
          type="range"
          min={0}
          max={199}
          value={tIdx}
          onChange={(e) => setTIdx(Number(e.target.value))}
          className="flex-1 min-w-[200px]"
        />
        <span className="font-mono text-xs text-white">
          t = {snap ? snap.t_value.toFixed(1) : (tIdx * 0.1).toFixed(1)} s
        </span>
        {snap?.is_forecast_region && (
          <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/40 text-[11px] font-mono text-amber-300">
            TEMPORAL FORECAST REGION (t &ge; 15.0)
          </span>
        )}
      </div>

      {snap ? (
        <div className="grid lg:grid-cols-2 gap-5">
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">
              PINN Prediction — {field.replace("_pred", "").replace("_centered", "")}
            </h3>
            <PlotlyChart
              data={[
                {
                  z: reshapeGrid(snap[field]),
                  x: snap.x.slice(0, 100),
                  y: Array.from({ length: 50 }, (_, j) => snap.y[j * 100]),
                  type: "contour",
                  colorscale: field === "p_pred_centered" ? "Viridis" : "RdBu",
                },
              ]}
              layout={{ xaxis: { title: "x / D" }, yaxis: { title: "y / D", scaleanchor: "x" } }}
              className="w-full h-72"
            />
          </div>

          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">
              Reference Nektar++ DNS Velocity u (t = {snap.t_value.toFixed(1)} s)
            </h3>
            <PlotlyChart
              data={[
                {
                  z: reshapeGrid(snap.u_true),
                  x: snap.x.slice(0, 100),
                  y: Array.from({ length: 50 }, (_, j) => snap.y[j * 100]),
                  type: "contour",
                  colorscale: "RdBu",
                },
              ]}
              layout={{ xaxis: { title: "x / D" }, yaxis: { title: "y / D", scaleanchor: "x" } }}
              className="w-full h-72"
            />
          </div>
        </div>
      ) : (
        <div className="h-72 rounded-lg border border-slate-800 bg-[#0b1224] flex items-center justify-center text-xs text-slate-400">
          Loading cylinder wake prediction (or training pending)...
        </div>
      )}

      {cyl?.pinn && (
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h3 className="text-sm font-semibold text-white mb-3">
            Spatial Reconstruction vs Temporal Forecasting Metrics
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Recon u Rel L2</th>
                  <th className="py-2 pr-4">Recon p Rel L2</th>
                  <th className="py-2 pr-4">Forecast u Rel L2 (t&ge;15)</th>
                  <th className="py-2">Continuity Residual MSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {["baseline", "pinn"].map((k) => (
                  <tr key={k}>
                    <td className="py-2 pr-4 text-cyan-300 uppercase">{k}</td>
                    <td className="py-2 pr-4">{cyl[k].spatial_reconstruction.u.rel_l2.toFixed(4)}</td>
                    <td className="py-2 pr-4">
                      {cyl[k].spatial_reconstruction.p_gauge_centered.rel_l2.toFixed(4)}
                    </td>
                    <td className="py-2 pr-4">{cyl[k].temporal_forecast.u.rel_l2.toFixed(4)}</td>
                    <td className="py-2">{cyl[k].continuity_residual_mse.toExponential(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
