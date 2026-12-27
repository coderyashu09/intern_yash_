"use client";

import React from "react";
import { useQuery } from "@tanstack/react-query";
import { apiFetch, API_BASE } from "@/lib/api";

export default function ModelsComparisonPage() {
  const { data: modelsData } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch("/api/v1/models"),
  });
  const { data: evalData } = useQuery({
    queryKey: ["eval-summary"],
    queryFn: () => apiFetch("/api/v1/evaluation/summary"),
  });

  const afBase = evalData?.airfrans?.baseline;
  const afRans = evalData?.airfrans?.rans_pinn;

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Model Comparison &amp; Registry</h1>
        <p className="text-xs text-slate-400">
          Side-by-side comparison of conventional supervised baselines versus Physics-Informed Neural Networks using real test metrics
        </p>
      </div>

      {afBase && afRans && (
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-4">
          <h2 className="text-sm font-semibold text-white">
            AirfRANS Steady Turbulent RANS Surrogate Comparison
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">u_x Rel L2</th>
                  <th className="py-2 pr-4">u_y Rel L2</th>
                  <th className="py-2 pr-4">p Rel L2</th>
                  <th className="py-2 pr-4">nu_t Rel L2</th>
                  <th className="py-2 pr-4">Cl MAE (15 cases)</th>
                  <th className="py-2 pr-4">Norm Continuity RMS</th>
                  <th className="py-2">Params</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {[afBase, afRans].map((m: any) => (
                  <tr key={m.model_tag}>
                    <td className="py-2.5 pr-4 text-cyan-300">{m.model_tag}</td>
                    <td className="py-2.5 pr-4">{m.field_metrics.ux.rel_l2.toFixed(4)}</td>
                    <td className="py-2.5 pr-4">{m.field_metrics.uy.rel_l2.toFixed(4)}</td>
                    <td className="py-2.5 pr-4">{m.field_metrics.p.rel_l2.toFixed(4)}</td>
                    <td className="py-2.5 pr-4">{m.field_metrics.nut.rel_l2.toFixed(4)}</td>
                    <td className="py-2.5 pr-4">{m.aerodynamic_surface_metrics.cl_mae.toFixed(4)}</td>
                    <td className="py-2.5 pr-4">
                      {m.physics_residuals.normalized_continuity_rms.toExponential(2)}
                    </td>
                    <td className="py-2.5">{m.param_count.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <img
            src={`${API_BASE}/api/v1/evaluation/plots/airfrans_model_comparison.png`}
            alt="AirfRANS Model Comparison"
            className="w-full max-w-4xl rounded border border-slate-800"
          />
        </div>
      )}

      {evalData?.extrapolation && (
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-3">
          <h2 className="text-sm font-semibold text-white">
            Interpolation vs Operating-Condition Extrapolation (Relative L2)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Regime</th>
                  <th className="py-2 pr-4">Cases</th>
                  <th className="py-2 pr-4">u_x L2</th>
                  <th className="py-2 pr-4">u_y L2</th>
                  <th className="py-2 pr-4">p L2</th>
                  <th className="py-2">nu_t L2</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {Object.entries(evalData.extrapolation).flatMap(([mName, regimes]: [string, any]) =>
                  Object.entries(regimes).map(([rName, stats]: [string, any]) => (
                    <tr key={`${mName}-${rName}`}>
                      <td className="py-2 pr-4 text-cyan-300">{mName}</td>
                      <td className="py-2 pr-4 text-slate-200">{rName}</td>
                      <td className="py-2 pr-4">{stats.n_cases}</td>
                      <td className="py-2 pr-4">{stats.ux_rel_l2}</td>
                      <td className="py-2 pr-4">{stats.uy_rel_l2}</td>
                      <td className="py-2 pr-4">{stats.p_rel_l2}</td>
                      <td className="py-2">{stats.nut_rel_l2}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
        <h2 className="text-sm font-semibold text-white mb-3">All Registered Model Checkpoints</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left font-mono">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">Version</th>
                <th className="py-2 pr-4">Module</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Size (KB)</th>
                <th className="py-2">Artifact SHA-256 (prefix)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(modelsData?.models || []).map((m: any) => (
                <tr key={m.id}>
                  <td className="py-2.5 pr-4 text-white">{m.model_name}</td>
                  <td className="py-2.5 pr-4">{m.version}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{m.module_name}</td>
                  <td className="py-2.5 pr-4">
                    <span className={m.status === "ready" ? "text-emerald-400" : "text-rose-400"}>
                      {m.status}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4">{(m.artifact_size_bytes / 1024).toFixed(1)}</td>
                  <td className="py-2.5 text-slate-400">{m.artifact_sha256.slice(0, 16)}...</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
