"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Download, FileText } from "lucide-react";
import { apiFetch, API_BASE, getStoredToken } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";

export default function ReportsCenterPage() {
  const { user } = useAuthStore();
  const [selectedExp, setSelectedExp] = useState<number>(0);
  const [fmt, setFmt] = useState<"pdf" | "csv" | "json" | "vtk">("pdf");
  const [msg, setMsg] = useState("");

  const { data: exps } = useQuery({
    queryKey: ["experiments"],
    queryFn: () => apiFetch("/api/v1/experiments"),
    enabled: Boolean(user),
  });

  const { data: reps, refetch } = useQuery({
    queryKey: ["reports"],
    queryFn: () => apiFetch("/api/v1/reports"),
    enabled: Boolean(user),
  });

  if (!user) {
    return (
      <div className="p-6 max-w-4xl mx-auto">
        <div className="p-6 rounded-lg border border-slate-800 bg-[#0b1224] text-sm text-slate-300 space-y-3">
          <div>Sign in to generate and download scientific reports.</div>
          <Link href="/login" className="inline-block px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold text-xs">
            Sign In
          </Link>
        </div>
      </div>
    );
  }

  async function handleGenerate() {
    setMsg("");
    const expId = selectedExp || exps?.experiments?.[0]?.id;
    if (!expId) {
      setMsg("Save an experiment first in the Simulation Workspace.");
      return;
    }
    try {
      await apiFetch("/api/v1/reports", {
        method: "POST",
        body: JSON.stringify({ experiment_id: expId, format: fmt }),
      });
      setMsg(`Generated ${fmt.toUpperCase()} report for Experiment #${expId}.`);
      refetch();
    } catch (err: any) {
      setMsg(`Error: ${err.message}`);
    }
  }

  async function handleDownload(id: number, format: string) {
    const token = getStoredToken();
    const resp = await fetch(`${API_BASE}/api/v1/reports/${id}/download`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aerotwin_report_${id}.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Scientific Report Center</h1>
        <p className="text-xs text-slate-400">
          Generate verifiable PDF, CSV, JSON, and ParaView-compatible VTK reports directly from saved experiments
        </p>
      </div>

      <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224] flex flex-wrap items-end gap-4 text-xs">
        <div className="flex-1 min-w-[220px]">
          <label className="block text-slate-400 mb-1">Select Experiment</label>
          <select
            value={selectedExp || exps?.experiments?.[0]?.id || ""}
            onChange={(e) => setSelectedExp(Number(e.target.value))}
            className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white"
          >
            {(exps?.experiments || []).map((e: any) => (
              <option key={e.id} value={e.id}>
                #{e.id} — {e.title}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-slate-400 mb-1">Export Format</label>
          <select
            value={fmt}
            onChange={(e) => setFmt(e.target.value as any)}
            className="px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white font-mono uppercase"
          >
            <option value="pdf">PDF Report</option>
            <option value="csv">CSV Surface Cp</option>
            <option value="json">JSON Full Payload</option>
            <option value="vtk">VTK Field Grid</option>
          </select>
        </div>
        <button
          onClick={handleGenerate}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold hover:bg-cyan-400"
        >
          <FileText size={14} /> Generate Report
        </button>
      </div>

      {msg && <div className="text-xs text-cyan-300">{msg}</div>}

      <div className="rounded-lg border border-slate-800 bg-[#0b1224] overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-slate-800 font-mono">
            <tr>
              <th className="py-3 px-4">Report ID</th>
              <th className="py-3 px-4">Title</th>
              <th className="py-3 px-4">Format</th>
              <th className="py-3 px-4">Created</th>
              <th className="py-3 px-4">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {(reps?.reports || []).map((r: any) => (
              <tr key={r.id}>
                <td className="py-3 px-4 font-mono text-cyan-300">#{r.id}</td>
                <td className="py-3 px-4 text-white">{r.title}</td>
                <td className="py-3 px-4 font-mono uppercase">{r.format}</td>
                <td className="py-3 px-4 font-mono text-slate-400">{r.created_at.slice(0, 19)}</td>
                <td className="py-3 px-4">
                  <button
                    onClick={() => handleDownload(r.id, r.format)}
                    className="inline-flex items-center gap-1 text-cyan-300 hover:underline font-mono"
                  >
                    <Download size={12} /> Download
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
