"use client";

import React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";

export default function ExperimentsHistoryPage() {
  const { user } = useAuthStore();
  const { data, error } = useQuery({
    queryKey: ["experiments"],
    queryFn: () => apiFetch("/api/v1/experiments"),
    enabled: Boolean(user),
  });

  if (!user) {
    return (
      <div className="p-6 max-w-4xl mx-auto">
        <div className="p-6 rounded-lg border border-slate-800 bg-[#0b1224] text-sm text-slate-300 space-y-3">
          <div>Sign in to view and manage your saved aerodynamic experiments.</div>
          <Link href="/login" className="inline-block px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold text-xs">
            Sign In
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Experiment History</h1>
          <p className="text-xs text-slate-400">Persisted simulation runs with parameters and predicted aerodynamic coefficients</p>
        </div>
        <Link href="/simulate" className="px-4 py-2 rounded bg-cyan-500 text-slate-950 text-xs font-semibold">
          New Simulation
        </Link>
      </div>

      {error && <div className="text-xs text-rose-400">{(error as any).message}</div>}

      <div className="rounded-lg border border-slate-800 bg-[#0b1224] overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-slate-800 font-mono">
            <tr>
              <th className="py-3 px-4">ID</th>
              <th className="py-3 px-4">Title</th>
              <th className="py-3 px-4">Airfoil</th>
              <th className="py-3 px-4">Model</th>
              <th className="py-3 px-4">Cl / Cd_p</th>
              <th className="py-3 px-4">Created</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {(data?.experiments || []).map((e: any) => (
              <tr key={e.id}>
                <td className="py-3 px-4 font-mono text-cyan-300">#{e.id}</td>
                <td className="py-3 px-4 text-white font-medium">{e.title}</td>
                <td className="py-3 px-4 font-mono">{e.airfoil_id}</td>
                <td className="py-3 px-4 font-mono text-slate-400">{e.model_name}</td>
                <td className="py-3 px-4 font-mono">
                  Cl={e.summary?.cl_pressure_integrated ?? "—"} | Cd_p={e.summary?.cd_pressure_only ?? "—"}
                </td>
                <td className="py-3 px-4 text-slate-400 font-mono">{e.created_at.slice(0, 19)}</td>
              </tr>
            ))}
            {(data?.experiments || []).length === 0 && (
              <tr>
                <td colSpan={6} className="py-6 text-center text-slate-500">
                  No saved experiments yet. Run a prediction in the Simulation Workspace and click Save Experiment.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
