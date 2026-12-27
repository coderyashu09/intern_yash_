"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, Download, Play, RotateCcw, Save, Upload } from "lucide-react";
import { apiFetch, API_BASE, getStoredToken } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";
import { PlotlyChart } from "@/components/PlotlyChart";
import type { FieldName } from "@/components/Airfoil3DScene";

const Airfoil3DScene = dynamic(
  () => import("@/components/Airfoil3DScene").then((m) => m.Airfoil3DScene),
  { ssr: false, loading: () => <div className="h-[460px] rounded-lg bg-slate-900/50 animate-pulse" /> }
);

export default function SimulationWorkspacePage() {
  const { user } = useAuthStore();
  const [airfoilId, setAirfoilId] = useState("n0012");
  const [searchQ, setSearchQ] = useState("");
  const [alphaDeg, setAlphaDeg] = useState(6.0);
  const [reynolds, setReynolds] = useState(4.0e6);
  const [chord, setChord] = useState(1.0);
  const [nu, setNu] = useState(1.562e-5);
  const [uInf, setUInf] = useState(Number(((4.0e6 * 1.562e-5) / 1.0).toFixed(3)));
  const [modelName, setModelName] = useState("airfrans_rans_pinn");
  const [fieldName, setFieldName] = useState<FieldName>("speed");
  const [nx, setNx] = useState(110);
  const [ny, setNy] = useState(70);

  const [simResult, setSimResult] = useState<any>(null);
  const [probed, setProbed] = useState<{ x: number; y: number; value: number } | null>(null);
  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");
  const [running, setRunning] = useState(false);

  const { data: airfoilsData, refetch: refetchAirfoils } = useQuery({
    queryKey: ["airfoils-list", searchQ],
    queryFn: () => apiFetch(`/api/v1/airfoils?q=${encodeURIComponent(searchQ)}&limit=40`),
  });

  const { data: geomData } = useQuery({
    queryKey: ["airfoil-geom", airfoilId],
    queryFn: () => apiFetch(`/api/v1/airfoils/${encodeURIComponent(airfoilId)}`),
    enabled: Boolean(airfoilId),
  });

  const { data: modelsData } = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch("/api/v1/models"),
  });

  const airfransModels = (modelsData?.models || []).filter((m: any) => m.module_name === "airfrans_2d");
  const selectedModelObj = airfransModels.find((m: any) => m.model_name === modelName);
  const modelReady = selectedModelObj?.status === "ready";

  // Keep Re = U_inf * c / nu physically synchronized unless user manually breaks it
  useEffect(() => {
    setUInf(Number(((reynolds * nu) / Math.max(chord, 0.05)).toFixed(3)));
  }, [reynolds, chord, nu]);

  const expectedRe = (uInf * chord) / Math.max(nu, 1e-12);
  const reMismatchPct = (Math.abs(expectedRe - reynolds) / Math.max(reynolds, 1)) * 100;

  async function handleRunPrediction() {
    setError("");
    setStatusMsg("");
    if (!user) {
      setError("Please sign in first to execute and save model predictions.");
      return;
    }
    if (reMismatchPct > 5.0) {
      setError(`Physical consistency check failed: Re=${reynolds.toExponential(2)} vs U_inf*c/nu=${expectedRe.toExponential(2)}.`);
      return;
    }
    setRunning(true);
    try {
      const res = await apiFetch("/api/v1/simulations/airfoil", {
        method: "POST",
        body: JSON.stringify({
          airfoil_id: airfoilId,
          alpha_deg: alphaDeg,
          reynolds,
          u_inf: uInf,
          chord,
          nu,
          model_name: modelName,
          nx,
          ny,
        }),
      });
      setSimResult(res);
      setProbed(null);
      setStatusMsg(`Inference completed in ${res.inference_ms} ms (Job #${res.simulation_job_id})`);
    } catch (err: any) {
      setError(err.message || "Prediction failed");
    } finally {
      setRunning(false);
    }
  }

  async function handleUploadDat(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await apiFetch("/api/v1/airfoils/upload", {
        method: "POST",
        body: form,
      });
      setAirfoilId(res.airfoil_id);
      setStatusMsg(`Uploaded custom airfoil '${res.name}' (${res.n_points} pts).`);
      refetchAirfoils();
    } catch (err: any) {
      setError(err.message || "Upload failed");
    }
  }

  async function handleSaveExperiment() {
    if (!simResult) return;
    setError("");
    try {
      const saved = await apiFetch("/api/v1/experiments", {
        method: "POST",
        body: JSON.stringify({
          title: `${airfoilId} | AoA=${alphaDeg} deg | Re=${(reynolds / 1e6).toFixed(2)}M`,
          module_name: "airfrans_2d",
          airfoil_id: airfoilId,
          model_name: modelName,
          params: simResult.operating_conditions,
          summary: simResult.aerodynamics,
          simulation_job_id: simResult.simulation_job_id,
        }),
      });
      setStatusMsg(`Saved Experiment #${saved.id}. Generating reports is enabled below.`);
      setSimResult((prev: any) => ({ ...prev, saved_experiment_id: saved.id }));
    } catch (err: any) {
      setError(err.message || "Could not save experiment");
    }
  }

  async function handleExport(fmt: "pdf" | "csv" | "json" | "vtk") {
    if (!simResult?.saved_experiment_id) {
      setError("Save the experiment first before exporting a formal report.");
      return;
    }
    try {
      const rep = await apiFetch("/api/v1/reports", {
        method: "POST",
        body: JSON.stringify({ experiment_id: simResult.saved_experiment_id, format: fmt }),
      });
      const token = getStoredToken();
      const resp = await fetch(`${API_BASE}${rep.download_url}`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `aerotwin_exp_${simResult.saved_experiment_id}.${fmt}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err: any) {
      setError(err.message || "Export failed");
    }
  }

  function handleReset() {
    setAirfoilId("n0012");
    setAlphaDeg(6.0);
    setReynolds(4.0e6);
    setChord(1.0);
    setNu(1.562e-5);
    setSimResult(null);
    setError("");
    setStatusMsg("");
  }

  const activePoints = simResult?.airfoil?.points || geomData?.points || [];

  return (
    <div className="p-5 max-w-[1600px] mx-auto space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">Aerodynamic Digital Twin Simulation Workspace</h1>
          <p className="text-xs text-slate-400">
            Configure geometry, physical conditions, and run real trained AirfRANS surrogate inference
          </p>
        </div>
        {!user && (
          <Link
            href="/login"
            className="px-3 py-1.5 rounded bg-amber-500/15 border border-amber-500/40 text-amber-300 text-xs"
          >
            Sign in required to run predictions
          </Link>
        )}
      </div>

      {error && (
        <div className="p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-300">
          {error}
        </div>
      )}
      {statusMsg && (
        <div className="p-3 rounded border border-cyan-500/40 bg-cyan-500/10 text-xs text-cyan-200">
          {statusMsg}
        </div>
      )}

      <div className="grid xl:grid-cols-12 gap-5">
        {/* Left Control Panel */}
        <div className="xl:col-span-4 space-y-4 p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
          <div className="space-y-2">
            <label className="block text-xs font-medium text-slate-300">Search UIUC / Custom Airfoil</label>
            <input
              type="text"
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Filter e.g. n0012, naca2412, clarky..."
              className="w-full px-3 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs text-white"
            />
            <select
              value={airfoilId}
              onChange={(e) => setAirfoilId(e.target.value)}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-xs text-white"
            >
              <option value="n0012">n0012 — NACA 0012</option>
              {(airfoilsData?.items || []).map((a: any) => (
                <option key={a.airfoil_id} value={a.airfoil_id}>
                  {a.airfoil_id} — {a.name} (t/c={(a.max_thickness_ratio * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
            <label className="inline-flex items-center gap-2 text-[11px] text-cyan-300 cursor-pointer hover:underline">
              <Upload size={13} /> Upload Custom .DAT Coordinate File
              <input type="file" accept=".dat" onChange={handleUploadDat} className="hidden" />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Angle of Attack (°)</label>
              <input
                type="number"
                step="0.5"
                value={alphaDeg}
                onChange={(e) => setAlphaDeg(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Reynolds Number</label>
              <input
                type="number"
                step="100000"
                value={reynolds}
                onChange={(e) => setReynolds(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">U_inf (m/s)</label>
              <input
                type="number"
                step="0.5"
                value={uInf}
                onChange={(e) => setUInf(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Chord (m)</label>
              <input
                type="number"
                step="0.1"
                value={chord}
                onChange={(e) => setChord(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-white font-mono"
              />
            </div>
          </div>

          {reMismatchPct > 5.0 && (
            <div className="p-2 rounded bg-rose-500/15 border border-rose-500/40 text-[11px] text-rose-300">
              Inconsistent Re vs U_inf*c/nu ({reMismatchPct.toFixed(1)}% mismatch). Adjust Re or U_inf.
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Surrogate Model</label>
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-white"
              >
                <option value="airfrans_rans_pinn">RANS-Informed ResNet</option>
                <option value="airfrans_mlp_baseline">MLP Baseline</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Visualization Field</label>
              <select
                value={fieldName}
                onChange={(e) => setFieldName(e.target.value as FieldName)}
                className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-white"
              >
                <option value="speed">Velocity Magnitude |U|</option>
                <option value="p_kinematic">Pressure (P/rho)</option>
                <option value="nut">Turbulent Viscosity (nu_t)</option>
                <option value="vorticity">Derived Vorticity</option>
                <option value="ux">Velocity u_x</option>
                <option value="uy">Velocity u_y</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">Grid Resolution</label>
              <select
                value={`${nx}x${ny}`}
                onChange={(e) => {
                  const [x, y] = e.target.value.split("x").map(Number);
                  setNx(x);
                  setNy(y);
                }}
                className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-white"
              >
                <option value="80x50">80 x 50 (Fast)</option>
                <option value="110x70">110 x 70 (Standard)</option>
                <option value="150x100">150 x 100 (High)</option>
              </select>
            </div>
            <div className="flex items-end">
              <div className="text-[11px] font-mono">
                Status:{" "}
                <span className={modelReady ? "text-emerald-400" : "text-rose-400"}>
                  {modelReady ? "READY" : "MODEL NOT READY"}
                </span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-2">
            <button
              onClick={handleRunPrediction}
              disabled={running || !modelReady}
              className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded bg-cyan-500 text-slate-950 font-semibold text-xs hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play size={14} /> {running ? "Computing..." : "Run Prediction"}
            </button>
            <button
              onClick={handleReset}
              className="inline-flex items-center gap-1 py-2 px-3 rounded border border-slate-700 text-xs text-slate-300 hover:border-slate-500"
            >
              <RotateCcw size={13} /> Reset
            </button>
          </div>

          {simResult && (
            <div className="pt-3 border-t border-slate-800 space-y-2">
              <button
                onClick={handleSaveExperiment}
                className="w-full inline-flex items-center justify-center gap-1.5 py-2 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-500"
              >
                <Save size={14} /> Save Experiment
              </button>
              {simResult.saved_experiment_id && (
                <div className="grid grid-cols-4 gap-1.5">
                  {(["pdf", "csv", "json", "vtk"] as const).map((fmt) => (
                    <button
                      key={fmt}
                      onClick={() => handleExport(fmt)}
                      className="inline-flex items-center justify-center gap-1 py-1.5 rounded border border-slate-700 bg-slate-900 text-[11px] uppercase text-cyan-300 hover:border-cyan-400"
                    >
                      <Download size={11} /> {fmt}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right 3D Field & Results */}
        <div className="xl:col-span-8 space-y-4">
          <Airfoil3DScene
            airfoilPoints={activePoints}
            surfaceCp={simResult?.surface?.cp}
            fieldGrid={simResult?.field_grid}
            fieldName={fieldName}
            mode="simulation"
            onProbe={setProbed}
            className="w-full h-[460px]"
          />

          {probed && (
            <div className="px-4 py-2 rounded border border-cyan-500/30 bg-cyan-500/10 text-xs font-mono text-cyan-200">
              Probed Point: x/c = {probed.x}, y/c = {probed.y} → {fieldName} = {probed.value}
            </div>
          )}

          {simResult && (
            <>
              {simResult.out_of_distribution && (
                <div className="p-3 rounded border border-amber-500/40 bg-amber-500/10 text-xs text-amber-200 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertTriangle size={14} /> Out-of-Distribution / Envelope Warning
                  </div>
                  {simResult.warnings.map((w: string, i: number) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}

              <div className="grid sm:grid-cols-4 gap-3">
                <div className="p-3.5 rounded-lg border border-slate-800 bg-[#0b1224]">
                  <div className="text-[11px] text-slate-400">Lift Coefficient (Cl)</div>
                  <div className="text-lg font-bold font-mono text-cyan-300">
                    {simResult.aerodynamics.cl_pressure_integrated}
                  </div>
                  <div className="text-[10px] text-slate-500">Pressure-integrated</div>
                </div>
                <div className="p-3.5 rounded-lg border border-slate-800 bg-[#0b1224]">
                  <div className="text-[11px] text-slate-400">Pressure Drag (Cd_p)</div>
                  <div className="text-lg font-bold font-mono text-white">
                    {simResult.aerodynamics.cd_pressure_only}
                  </div>
                  <div className="text-[10px] text-slate-500">Excludes skin friction</div>
                </div>
                <div className="p-3.5 rounded-lg border border-slate-800 bg-[#0b1224]">
                  <div className="text-[11px] text-slate-400">Continuity RMS</div>
                  <div className="text-lg font-bold font-mono text-emerald-400">
                    {simResult.physics_consistency.continuity_rms_s_inv} s⁻¹
                  </div>
                  <div className="text-[10px] text-slate-500">Autograd residual</div>
                </div>
                <div className="p-3.5 rounded-lg border border-slate-800 bg-[#0b1224]">
                  <div className="text-[11px] text-slate-400">Inference Latency</div>
                  <div className="text-lg font-bold font-mono text-white">{simResult.inference_ms} ms</div>
                  <div className="text-[10px] text-slate-500">{simResult.model_name}</div>
                </div>
              </div>

              <div className="p-4 rounded-lg border border-slate-800 bg-[#0b1224]">
                <h3 className="text-sm font-semibold text-white mb-2">
                  Surface Pressure Coefficient Distribution (Cp vs x/c)
                </h3>
                <PlotlyChart
                  data={[
                    {
                      x: simResult.surface.x,
                      y: simResult.surface.cp,
                      mode: "lines+markers",
                      marker: { size: 4, color: "#22d3ee" },
                      line: { color: "#38bdf8", width: 1.5 },
                      name: "Predicted Cp",
                    },
                  ]}
                  layout={{
                    xaxis: { title: "x / c" },
                    yaxis: { title: "Cp (inverted)", autorange: "reversed" },
                  }}
                  className="w-full h-72"
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
