"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Play, RefreshCw, Shield, Square, Database, HardDrive } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";

export default function AdminDashboardPage() {
  const { user } = useAuthStore();
  const isAdmin = user?.roles?.includes("admin");

  const [moduleName, setModuleName] = useState("burgers_1d");
  const [modelTag, setModelTag] = useState("burgers_pinn_run2");
  const [epochs, setEpochs] = useState(500);
  const [statusMsg, setStatusMsg] = useState("");

  const { data: telemetry, refetch: refetchTel } = useQuery({
    queryKey: ["admin-telemetry"],
    queryFn: () => apiFetch("/api/v1/system/telemetry"),
    enabled: Boolean(isAdmin),
    refetchInterval: 5000,
  });
  const { data: jobsData, refetch: refetchJobs } = useQuery({
    queryKey: ["training-jobs"],
    queryFn: () => apiFetch("/api/v1/training/jobs"),
    enabled: Boolean(isAdmin),
    refetchInterval: 4000,
  });
  const { data: usersData, refetch: refetchUsers } = useQuery({
    queryKey: ["admin-users"],
    queryFn: () => apiFetch("/api/v1/admin/users"),
    enabled: Boolean(isAdmin),
  });
  const { data: modelsData, refetch: refetchModels } = useQuery({
    queryKey: ["admin-models"],
    queryFn: () => apiFetch("/api/v1/models"),
    enabled: Boolean(isAdmin),
  });
  const { data: logsData } = useQuery({
    queryKey: ["admin-logs"],
    queryFn: () => apiFetch("/api/v1/admin/audit-logs"),
    enabled: Boolean(isAdmin),
  });

  if (!user || !isAdmin) {
    return (
      <div className="p-6 max-w-3xl mx-auto">
        <div className="p-6 rounded-lg border border-amber-500/40 bg-amber-500/10 text-sm text-amber-200 space-y-3">
          <div className="font-semibold flex items-center gap-2">
            <Shield size={18} /> Administrator Authorization Required
          </div>
          <p className="text-xs">
            Only authenticated administrators may manage users, launch background training workers, verify datasets,
            promote models, or run database backups.
          </p>
          <Link href="/login" className="inline-block px-4 py-2 rounded bg-amber-500 text-slate-950 font-semibold text-xs">
            Sign In as Admin
          </Link>
        </div>
      </div>
    );
  }

  async function handleStartTraining(e: React.FormEvent) {
    e.preventDefault();
    setStatusMsg("");
    try {
      const res = await apiFetch("/api/v1/training/jobs", {
        method: "POST",
        body: JSON.stringify({
          module_name: moduleName,
          model_tag: modelTag,
          mode: "smoke",
          epochs,
        }),
      });
      setStatusMsg(`Queued Training Job #${res.id} (${res.module_name}). Ensure training worker is running.`);
      refetchJobs();
    } catch (err: any) {
      setStatusMsg(`Error: ${err.message}`);
    }
  }

  async function handleCancelJob(id: number) {
    await apiFetch(`/api/v1/training/jobs/${id}/cancel`, { method: "POST" });
    refetchJobs();
  }

  async function handleResumeJob(id: number) {
    await apiFetch(`/api/v1/training/jobs/${id}/resume`, { method: "POST" });
    refetchJobs();
  }

  async function handleToggleUser(id: number) {
    await apiFetch(`/api/v1/admin/users/${id}/toggle-active`, { method: "POST" });
    refetchUsers();
  }

  async function handleVerifyDatasets() {
    setStatusMsg("Running dataset integrity audit...");
    const res = await apiFetch("/api/v1/admin/datasets/verify", { method: "POST" });
    setStatusMsg(`Verified ${res.airfrans_complete} AirfRANS simulations.`);
    refetchTel();
  }

  async function handleBackup() {
    const res = await apiFetch("/api/v1/admin/backup", { method: "POST" });
    setStatusMsg(`Created database backup: ${res.backup_file}`);
  }

  async function handlePromote(id: number) {
    const res = await apiFetch(`/api/v1/models/${id}/promote`, { method: "POST" });
    setStatusMsg(`Promoted ${res.model_name} ${res.version} to active production.`);
    refetchModels();
  }

  const hw = telemetry?.hardware || {};

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Shield className="text-amber-400" size={22} /> Admin &amp; MLOps Control Center
          </h1>
          <p className="text-xs text-slate-400">
            Role-protected training worker orchestration, model promotion, dataset verification, and security audit logs
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={handleVerifyDatasets}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-700 bg-slate-900 text-xs text-cyan-300 hover:border-cyan-400"
          >
            <Database size={13} /> Verify Datasets
          </button>
          <button
            onClick={handleBackup}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-700 bg-slate-900 text-xs text-emerald-300 hover:border-emerald-400"
          >
            <HardDrive size={13} /> Backup DB
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="p-3 rounded border border-cyan-500/40 bg-cyan-500/10 text-xs text-cyan-200">
          {statusMsg}
        </div>
      )}

      {/* Hardware Telemetry */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">GPU Accelerator</div>
          <div className="font-mono font-bold text-emerald-400 mt-1">
            {hw.gpus?.[0]?.name || "CPU Mode"}
          </div>
        </div>
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">RAM Available</div>
          <div className="font-mono font-bold text-white mt-1">
            {hw.ram_available_gb ?? "—"} / {hw.ram_total_gb ?? "—"} GiB
          </div>
        </div>
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">Disk Free</div>
          <div className="font-mono font-bold text-white mt-1">{hw.disk_free_gb ?? "—"} GiB</div>
        </div>
        <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="text-slate-400">Active Jobs</div>
          <div className="font-mono font-bold text-cyan-300 mt-1">
            {telemetry?.counts?.running_training_jobs ?? 0}
          </div>
        </div>
      </div>

      {/* Start Training Form */}
      <form onSubmit={handleStartTraining} className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-4">
        <h2 className="text-sm font-semibold text-white">Queue Background Training Job</h2>
        <div className="grid sm:grid-cols-4 gap-3 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">Scientific Module</label>
            <select
              value={moduleName}
              onChange={(e) => setModuleName(e.target.value)}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white"
            >
              <option value="burgers_1d">burgers_1d</option>
              <option value="cylinder_wake_2d">cylinder_wake_2d</option>
              <option value="lid_driven_cavity_2d">lid_driven_cavity_2d</option>
              <option value="airfrans_2d">airfrans_2d</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Model Tag</label>
            <input
              type="text"
              value={modelTag}
              onChange={(e) => setModelTag(e.target.value)}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white font-mono"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Epochs</label>
            <input
              type="number"
              min={1}
              max={5000}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white font-mono"
            />
          </div>
          <div className="flex items-end">
            <button
              type="submit"
              className="w-full inline-flex items-center justify-center gap-1.5 py-2 px-4 rounded bg-cyan-500 text-slate-950 font-semibold hover:bg-cyan-400"
            >
              <Play size={14} /> Start Training
            </button>
          </div>
        </div>
      </form>

      {/* Training Jobs Queue */}
      <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
        <h2 className="text-sm font-semibold text-white mb-3">Training Worker Queue</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left font-mono">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">ID</th>
                <th className="py-2 pr-4">Module</th>
                <th className="py-2 pr-4">Tag</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Progress</th>
                <th className="py-2">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(jobsData?.jobs || []).map((j: any) => (
                <tr key={j.id}>
                  <td className="py-2 pr-4">#{j.id}</td>
                  <td className="py-2 pr-4">{j.module_name}</td>
                  <td className="py-2 pr-4 text-cyan-300">{j.model_tag}</td>
                  <td className="py-2 pr-4">{j.status}</td>
                  <td className="py-2 pr-4">{j.progress_pct}%</td>
                  <td className="py-2 flex gap-2">
                    <button onClick={() => handleCancelJob(j.id)} className="text-rose-400 hover:underline inline-flex items-center gap-1">
                      <Square size={11} /> Stop
                    </button>
                    <button onClick={() => handleResumeJob(j.id)} className="text-emerald-400 hover:underline inline-flex items-center gap-1">
                      <RefreshCw size={11} /> Resume
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Model Promotion & User Management */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h2 className="text-sm font-semibold text-white mb-3">Model Promotion Registry</h2>
          <div className="space-y-2 text-xs">
            {(modelsData?.models || []).map((m: any) => (
              <div key={m.id} className="flex items-center justify-between p-2.5 rounded border border-slate-800">
                <div>
                  <div className="font-mono text-white">{m.model_name}</div>
                  <div className="text-[11px] text-slate-400">{m.module_name}</div>
                </div>
                {m.is_active_production ? (
                  <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-mono text-[10px]">
                    ACTIVE PROD
                  </span>
                ) : (
                  <button
                    onClick={() => handlePromote(m.id)}
                    className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-cyan-300 hover:border-cyan-400"
                  >
                    Promote
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h2 className="text-sm font-semibold text-white mb-3">User Management</h2>
          <div className="space-y-2 text-xs">
            {(usersData?.users || []).map((u: any) => (
              <div key={u.id} className="flex items-center justify-between p-2.5 rounded border border-slate-800">
                <div>
                  <div className="font-mono text-white">
                    {u.username} <span className="text-cyan-300">({u.roles.join(",")})</span>
                  </div>
                  <div className="text-[11px] text-slate-400">{u.email}</div>
                </div>
                <button
                  onClick={() => handleToggleUser(u.id)}
                  className={`px-2.5 py-1 rounded border text-[11px] ${
                    u.is_active ? "border-rose-500/40 text-rose-300" : "border-emerald-500/40 text-emerald-300"
                  }`}
                >
                  {u.is_active ? "Deactivate" : "Activate"}
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Audit Logs */}
      <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
        <h2 className="text-sm font-semibold text-white mb-3">Security &amp; Operations Audit Trail</h2>
        <div className="max-h-56 overflow-y-auto text-xs font-mono space-y-1.5">
          {(logsData?.logs || []).slice(0, 25).map((l: any) => (
            <div key={l.id} className="text-slate-300 border-b border-slate-800/50 pb-1">
              <span className="text-slate-500">{l.created_at.slice(0, 19)}</span> |{" "}
              <span className="text-cyan-300">{l.action}</span> | {l.resource}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
