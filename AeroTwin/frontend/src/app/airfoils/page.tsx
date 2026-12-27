"use client";

import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download, Search, Upload } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function AirfoilsExplorerPage() {
  const [q, setQ] = useState("");
  const [selectedId, setSelectedId] = useState("n0012");
  const [compareId, setCompareId] = useState("naca2412");
  const [showNormals, setShowNormals] = useState(true);
  const [uploadMsg, setUploadMsg] = useState("");

  const { data: listData, refetch } = useQuery({
    queryKey: ["uiuc-airfoils", q],
    queryFn: () => apiFetch(`/api/v1/airfoils?q=${encodeURIComponent(q)}&limit=80`),
  });

  const { data: primary } = useQuery({
    queryKey: ["airfoil-detail", selectedId],
    queryFn: () => apiFetch(`/api/v1/airfoils/${encodeURIComponent(selectedId)}`),
    enabled: Boolean(selectedId),
  });

  const { data: secondary } = useQuery({
    queryKey: ["airfoil-detail", compareId],
    queryFn: () => apiFetch(`/api/v1/airfoils/${encodeURIComponent(compareId)}`),
    enabled: Boolean(compareId),
  });

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadMsg("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await apiFetch("/api/v1/airfoils/upload", { method: "POST", body: form });
      setSelectedId(res.airfoil_id);
      setUploadMsg(`Uploaded '${res.name}' (${res.n_points} points)`);
      refetch();
    } catch (err: any) {
      setUploadMsg(`Error (sign in required): ${err.message}`);
    }
  }

  function handleExportJson() {
    if (!primary) return;
    const blob = new Blob([JSON.stringify(primary, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${primary.airfoil_id}_geometry.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const traces: any[] = [];
  if (primary?.points) {
    const pts = primary.points;
    traces.push({
      x: pts.map((p: number[]) => p[0]),
      y: pts.map((p: number[]) => p[1]),
      mode: "lines+markers",
      marker: { size: 4, color: "#22d3ee" },
      line: { color: "#22d3ee", width: 2 },
      name: `${primary.airfoil_id} (Primary)`,
    });
    if (showNormals && primary.normals_out) {
      const nx: (number | null)[] = [];
      const ny: (number | null)[] = [];
      for (let i = 0; i < pts.length; i += 4) {
        const [x, y] = pts[i];
        const [ux, uy] = primary.normals_out[i];
        nx.push(x, x + ux * 0.06, null);
        ny.push(y, y + uy * 0.06, null);
      }
      traces.push({
        x: nx,
        y: ny,
        mode: "lines",
        line: { color: "#f59e0b", width: 1 },
        name: "Outward Normals",
      });
    }
  }
  if (secondary?.points && compareId !== selectedId) {
    const pts2 = secondary.points;
    traces.push({
      x: pts2.map((p: number[]) => p[0]),
      y: pts2.map((p: number[]) => p[1]),
      mode: "lines",
      line: { color: "#a855f7", width: 1.8, dash: "dash" },
      name: `${secondary.airfoil_id} (Compare)`,
    });
  }

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">UIUC Airfoil Geometry Engine</h1>
          <p className="text-xs text-slate-400">
            Browse all {listData?.total ?? 1684} normalized airfoils, inspect surface normals, compare profiles, or upload custom .dat coordinates
          </p>
        </div>
        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-800 border border-slate-700 text-xs text-cyan-300 cursor-pointer hover:border-cyan-400">
            <Upload size={14} /> Upload .DAT
            <input type="file" accept=".dat" onChange={handleUpload} className="hidden" />
          </label>
          <button
            onClick={handleExportJson}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-800 border border-slate-700 text-xs text-slate-200 hover:border-cyan-400"
          >
            <Download size={14} /> Export JSON
          </button>
        </div>
      </div>

      {uploadMsg && (
        <div className="p-3 rounded border border-cyan-500/30 bg-cyan-500/10 text-xs text-cyan-200">
          {uploadMsg}
        </div>
      )}

      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 space-y-3 p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="relative">
            <Search size={14} className="absolute left-3 top-2.5 text-slate-500" />
            <input
              type="text"
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search airfoil (e.g., n0012, s1223, e387)..."
              className="w-full pl-8 pr-3 py-2 rounded bg-slate-950 border border-slate-800 text-xs text-white"
            />
          </div>

          <div className="max-h-[420px] overflow-y-auto divide-y divide-slate-800/60 border border-slate-800 rounded">
            {(listData?.items || []).map((a: any) => (
              <div
                key={a.airfoil_id}
                onClick={() => setSelectedId(a.airfoil_id)}
                className={`p-2.5 cursor-pointer text-xs flex items-center justify-between ${
                  selectedId === a.airfoil_id ? "bg-cyan-500/15 text-cyan-300" : "hover:bg-slate-900"
                }`}
              >
                <div>
                  <div className="font-mono font-semibold">{a.airfoil_id}</div>
                  <div className="text-[11px] text-slate-400 truncate max-w-[180px]">{a.name}</div>
                </div>
                <div className="text-right font-mono text-[10px] text-slate-400">
                  <div>t/c {(a.max_thickness_ratio * 100).toFixed(1)}%</div>
                  <div>{a.n_points} pts</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-8 space-y-4">
          <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div className="text-sm font-semibold text-white">
                {primary ? `${primary.name} (${primary.airfoil_id})` : "Loading geometry..."}
              </div>
              <div className="flex items-center gap-3 text-xs">
                <label className="inline-flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={showNormals}
                    onChange={(e) => setShowNormals(e.target.checked)}
                  />
                  Show Normals
                </label>
                <input
                  type="text"
                  value={compareId}
                  onChange={(e) => setCompareId(e.target.value)}
                  placeholder="Compare ID"
                  className="px-2 py-1 rounded bg-slate-950 border border-slate-800 text-xs w-28 font-mono"
                />
              </div>
            </div>

            <PlotlyChart
              data={traces}
              layout={{
                xaxis: { title: "x / c", range: [-0.08, 1.08] },
                yaxis: { title: "y / c", scaleanchor: "x", scaleratio: 1 },
              }}
              className="w-full h-80"
            />
          </div>

          {primary && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-3 rounded border border-slate-800 bg-[#0b1224]">
                <div className="text-slate-400">Max Thickness</div>
                <div className="text-base font-mono font-bold text-white">
                  {(primary.max_thickness_ratio * 100).toFixed(2)}% c
                </div>
                <div className="text-[10px] text-slate-500">at x/c = {primary.max_thickness_x}</div>
              </div>
              <div className="p-3 rounded border border-slate-800 bg-[#0b1224]">
                <div className="text-slate-400">Max Camber</div>
                <div className="text-base font-mono font-bold text-cyan-300">
                  {(primary.max_camber_ratio * 100).toFixed(2)}% c
                </div>
                <div className="text-[10px] text-slate-500">at x/c = {primary.max_camber_x}</div>
              </div>
              <div className="p-3 rounded border border-slate-800 bg-[#0b1224]">
                <div className="text-slate-400">Coordinate Format</div>
                <div className="text-base font-mono font-bold text-white uppercase">
                  {primary.format_detected}
                </div>
                <div className="text-[10px] text-slate-500">{primary.n_points} vertices</div>
              </div>
              <div className="p-3 rounded border border-slate-800 bg-[#0b1224]">
                <div className="text-slate-400">CFD Labels Note</div>
                <div className="text-xs font-mono text-amber-300 mt-1">Geometry Only</div>
                <div className="text-[10px] text-slate-500">Non-NACA 4/5-digit marked OOD</div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
