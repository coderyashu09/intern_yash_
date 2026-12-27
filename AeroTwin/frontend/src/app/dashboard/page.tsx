"use client";

import React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Activity, Cpu, Database, FileText, FlaskConical, HardDrive, Wind } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function DashboardPage() {
  const { data: telemetry } = useQuery({
    queryKey: ["telemetry"],
    queryFn: () => apiFetch("/api/v1/system/telemetry"),
  });
  const { data: models } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch("/api/v1/models"),
  });
  const { data: evalSummary } = useQuery({
    queryKey: ["eval-summary"],
    queryFn: () => apiFetch("/api/v1/evaluation/summary"),
  });

  const counts = telemetry?.counts || {};
  const hw = telemetry?.hardware || {};
  const gpu = hw.gpus?.[0];

  const afBase = evalSummary?.airfrans?.baseline?.field_metrics;
  const afRans = evalSummary?.airfrans?.rans_pinn?.field_metrics;

  const chartData =
    afBase && afRans
      ? [
          {
            x: ["ux", "uy", "p", "nut"],
            y: ["ux", "uy", "p", "nut"].map((k) => afBase[k]?.rel_l2 ?? 0),
            name: "AirfRANS MLP Baseline",
            type: "bar",
            marker: { color: "#f59e0b" },
          },
          {
            x: ["ux", "uy", "p", "nut"],
            y: ["ux", "uy", "p", "nut"].map((k) => afRans[k]?.rel_l2 ?? 0),
            name: "AirfRANS RANS-Informed ResNet",
            type: "bar",
            marker: { color: "#22d3ee" },
          },
        ]
      : [];

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Engineering Control Dashboard</h1>
          <p className="text-xs text-slate-400">
            Live database telemetry, trained model readiness, and measured validation metrics
          </p>
        </div>
        <Link
          href="/simulate"
          className="inline-flex items-center gap-2 px-4 py-2 rounded bg-cyan-500 text-slate-950 text-xs font-semibold hover:bg-cyan-400"
        >
          <Wind size={15} /> Launch Aerodynamic Simulation
        </Link>
      </div>

      {/* Live KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Validated Datasets</span>
            <Database size={16} className="text-cyan-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-white">
            {counts.validated_datasets ?? "—"} / {counts.datasets ?? "—"}
          </div>
          <div className="text-[11px] text-slate-500 mt-1">SHA-256 integrity checked</div>
        </div>

        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Trained Models Ready</span>
            <Activity size={16} className="text-emerald-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-emerald-400">
            {counts.models_ready ?? "—"} / {counts.models_total ?? "—"}
          </div>
          <div className="text-[11px] text-slate-500 mt-1">
            Running training jobs: {counts.running_training_jobs ?? 0}
          </div>
        </div>

        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Experiments &amp; Runs</span>
            <FlaskConical size={16} className="text-blue-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-white">
            {counts.completed_experiments ?? 0} / {counts.completed_simulations ?? 0}
          </div>
          <div className="text-[11px] text-slate-500 mt-1">Saved experiments / inference runs</div>
        </div>

        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span>Generated Reports</span>
            <FileText size={16} className="text-amber-400" />
          </div>
          <div className="text-2xl font-bold font-mono text-white">{counts.reports ?? 0}</div>
          <div className="text-[11px] text-slate-500 mt-1">PDF, CSV, JSON, VTK exports</div>
        </div>
      </div>

      {/* Model Performance Chart & Hardware */}
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 min-w-0 overflow-hidden p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h2 className="text-sm font-semibold text-white mb-1">
            AirfRANS Held-Out Field Error Comparison (Relative L2)
          </h2>
          <p className="text-xs text-slate-400 mb-3">
            Actual measured error on held-out AirfRANS test cases (lower is better)
          </p>
          {chartData.length > 0 ? (
            <PlotlyChart
              data={chartData}
              layout={{ barmode: "group", yaxis: { title: "Relative L2 Error" } }}
              className="w-full h-72"
            />
          ) : (
            <div className="h-72 flex items-center justify-center text-xs text-slate-500 font-mono">
              AirfRANS evaluation metrics pending training completion...
            </div>
          )}
        </div>

        <div className="lg:col-span-5 min-w-0 p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Compute Hardware Status</h2>
            <Cpu size={16} className="text-cyan-400" />
          </div>
          <div className="space-y-2.5 text-xs">
            <div className="flex justify-between py-1.5 border-b border-slate-800/70">
              <span className="text-slate-400">Accelerator</span>
              <span className="font-mono text-emerald-400">{gpu ? gpu.name : "CPU Only"}</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/70">
              <span className="text-slate-400">GPU VRAM / CUDA</span>
              <span className="font-mono text-slate-200">
                {gpu ? `${gpu.vram_total_gb} GiB (CUDA ${gpu.cuda_version})` : "N/A"}
              </span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/70">
              <span className="text-slate-400">Host RAM (Avail / Total)</span>
              <span className="font-mono text-slate-200">
                {hw.ram_available_gb ?? "—"} / {hw.ram_total_gb ?? "—"} GiB
              </span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-800/70">
              <span className="text-slate-400">CPU Threads</span>
              <span className="font-mono text-slate-200">
                {hw.cpu_physical_cores ?? "—"} cores / {hw.cpu_logical_cores ?? "—"} threads
              </span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-slate-400 flex items-center gap-1">
                <HardDrive size={13} /> Free Disk
              </span>
              <span className="font-mono text-slate-200">
                {hw.disk_free_gb ?? "—"} / {hw.disk_total_gb ?? "—"} GiB
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Model Readiness Table */}
      <div className="min-w-0 p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
        <h2 className="text-sm font-semibold text-white mb-3">Registered Model Readiness</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 font-mono">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">Module</th>
                <th className="py-2 pr-4">Architecture</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2">Production</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(models?.models || []).map((m: any) => (
                <tr key={m.id}>
                  <td className="py-2.5 pr-4 font-mono text-white">{m.model_name}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{m.module_name}</td>
                  <td className="py-2.5 pr-4 text-slate-400">{m.architecture}</td>
                  <td className="py-2.5 pr-4">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                        m.status === "ready"
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                          : "bg-rose-500/15 text-rose-300 border border-rose-500/30"
                      }`}
                    >
                      {m.status === "ready" ? "READY" : "MODEL NOT READY"}
                    </span>
                  </td>
                  <td className="py-2.5 font-mono text-cyan-300">
                    {m.is_active_production ? "ACTIVE" : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
