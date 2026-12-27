"use client";

import React from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Database } from "lucide-react";
import { apiFetch, API_BASE } from "@/lib/api";

export default function DatasetsExplorerPage() {
  const { data } = useQuery({
    queryKey: ["datasets"],
    queryFn: () => apiFetch("/api/v1/datasets"),
  });
  const { data: eda } = useQuery({
    queryKey: ["eda-summary"],
    queryFn: () => apiFetch("/api/v1/datasets/eda-summary"),
  });

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Dataset Explorer &amp; Integrity Provenance</h1>
        <p className="text-xs text-slate-400">
          Read-only raw scientific datasets verified via SHA-256 hashes, schema validation, and leakage-free official splits
        </p>
      </div>

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(data?.datasets || []).map((d: any) => (
          <div key={d.id} className="p-4 rounded-lg border border-slate-800 bg-[#0b1224] space-y-2">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2 text-cyan-300 text-sm font-semibold">
                <Database size={16} />
                <span>{d.name}</span>
              </div>
              {d.integrity_verified && (
                <span className="inline-flex items-center gap-1 text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  <CheckCircle2 size={11} /> VERIFIED
                </span>
              )}
            </div>
            <div className="text-xs text-slate-400">
              Category: <span className="font-mono text-slate-200">{d.category}</span>
            </div>
            <div className="text-xs text-slate-400">
              License: <span className="text-slate-200">{d.license}</span>
            </div>
            <div className="text-xs text-slate-400">
              Records / Points: <span className="font-mono text-white">{d.record_count.toLocaleString()}</span>
            </div>
          </div>
        ))}
      </div>

      {data?.splits?.length > 0 && (
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <h2 className="text-sm font-semibold text-white mb-3">Leakage-Free AirfRANS Official Splits</h2>
          <table className="w-full text-xs text-left font-mono">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Split</th>
                <th className="py-2 pr-4">Train Cases</th>
                <th className="py-2 pr-4">Validation Cases</th>
                <th className="py-2 pr-4">Untouched Test Cases</th>
                <th className="py-2">Seed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {data.splits.map((s: any) => (
                <tr key={s.split_name}>
                  <td className="py-2 pr-4 text-cyan-300">{s.split_name}</td>
                  <td className="py-2 pr-4">{s.train_count}</td>
                  <td className="py-2 pr-4">{s.val_count}</td>
                  <td className="py-2 pr-4">{s.test_count}</td>
                  <td className="py-2">{s.seed}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {eda && (
        <div className="grid lg:grid-cols-2 gap-5">
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">AirfRANS Operating Envelope (N=1,000)</h3>
            <img
              src={`${API_BASE}/api/v1/evaluation/plots/eda_airfrans_distributions.png`}
              alt="AirfRANS Distributions"
              className="w-full rounded border border-slate-800"
            />
          </div>
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <h3 className="text-sm font-semibold text-white mb-2">UIUC Geometry Space (N=1,684)</h3>
            <img
              src={`${API_BASE}/api/v1/evaluation/plots/eda_uiuc_geometry_space.png`}
              alt="UIUC Geometry Space"
              className="w-full rounded border border-slate-800"
            />
          </div>
        </div>
      )}
    </div>
  );
}
