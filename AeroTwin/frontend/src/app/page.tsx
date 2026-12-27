"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, CheckCircle2, Cpu, Database, FlaskConical, ShieldCheck, SkipForward } from "lucide-react";
import { apiFetch } from "@/lib/api";

const Airfoil3DScene = dynamic(
  () => import("@/components/Airfoil3DScene").then((m) => m.Airfoil3DScene),
  { ssr: false, loading: () => <div className="h-[440px] rounded-lg bg-slate-900/50 animate-pulse" /> }
);

function generateNaca0012Points(n = 80): number[][] {
  const pts: number[][] = [];
  for (let i = 0; i <= n; i++) {
    const beta = (i / n) * Math.PI;
    const x = 0.5 * (1 - Math.cos(beta));
    const yt = 5 * 0.12 * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);
    pts.push([x, yt]);
  }
  const upper = pts.slice().reverse();
  const lower = pts.slice(1).map(([x, y]) => [x, -y]);
  return [...upper, ...lower];
}

export default function LandingPage() {
  const [introVisible, setIntroVisible] = useState(true);
  const naca0012 = useMemo(() => generateNaca0012Points(60), []);

  const { data: telemetry } = useQuery({
    queryKey: ["public-telemetry"],
    queryFn: () => apiFetch("/api/v1/system/telemetry"),
  });

  const { data: modelsData } = useQuery({
    queryKey: ["public-models"],
    queryFn: () => apiFetch("/api/v1/models"),
  });

  useEffect(() => {
    const timer = setTimeout(() => setIntroVisible(false), 3200);
    return () => clearTimeout(timer);
  }, []);

  const readyCount = telemetry?.counts?.models_ready ?? 0;
  const datasetCount = telemetry?.counts?.validated_datasets ?? 0;

  return (
    <div className="relative min-h-[calc(100vh-3.5rem)] bg-[#050914]">
      {/* Optional skippable intro banner */}
      {introVisible && (
        <div className="border-b border-cyan-500/30 bg-gradient-to-r from-cyan-950/60 via-slate-900 to-blue-950/60 px-6 py-2.5 flex items-center justify-between text-xs">
          <span className="font-mono text-cyan-300">
            INITIALIZING AEROTWIN DIGITAL TWIN ENGINE — INFOTACT SOLUTIONS SCIENTIFIC AI PLATFORM
          </span>
          <button
            onClick={() => setIntroVisible(false)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-slate-200 hover:text-cyan-300"
          >
            <SkipForward size={12} /> Skip Intro
          </button>
        </div>
      )}

      <section className="max-w-7xl mx-auto px-6 py-10 lg:py-14 grid lg:grid-cols-12 gap-8 items-center">
        <div className="lg:col-span-5 space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-cyan-500/30 bg-cyan-500/10 text-cyan-300 text-xs font-mono">
            <span>AEROTWIN v1.0</span>
            <span className="text-slate-500">|</span>
            <span>PHYSICS-INFORMED NEURAL NETWORKS</span>
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-5xl font-bold tracking-tight text-white leading-tight">
            Aerodynamic Digital Twin &amp; Fluid Flow Prediction
          </h1>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Real-data scientific AI combining automatic-differentiation Physics-Informed Neural Networks
            (1D Burgers, 2D Cylinder Wake, Lid-Driven Cavity) and a steady incompressible{" "}
            <span className="text-cyan-300 font-medium">AirfRANS</span> RANS surrogate validated against{" "}
            <span className="text-cyan-300 font-medium">NASA TMR NACA 0012</span> wind-tunnel and CFL3D
            benchmarks.
          </p>

          <div className="flex flex-wrap gap-3 pt-1">
            <Link
              href="/simulate"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-md bg-cyan-500 text-slate-950 font-semibold text-sm hover:bg-cyan-400 transition"
            >
              Enter Workspace <ArrowRight size={16} />
            </Link>
            <Link
              href="/dashboard"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-md border border-slate-700 bg-slate-900/80 text-slate-200 font-medium text-sm hover:border-cyan-400/50 transition"
            >
              Live System Dashboard
            </Link>
          </div>

          <div className="grid grid-cols-3 gap-3 pt-4 border-t border-slate-800/80">
            <div>
              <div className="text-xl font-bold font-mono text-white">1,000</div>
              <div className="text-[11px] text-slate-400">AirfRANS RANS Cases</div>
            </div>
            <div>
              <div className="text-xl font-bold font-mono text-cyan-300">1,684</div>
              <div className="text-[11px] text-slate-400">UIUC Airfoils Indexed</div>
            </div>
            <div>
              <div className="text-xl font-bold font-mono text-emerald-400">
                {readyCount}/{modelsData?.models?.length ?? 8}
              </div>
              <div className="text-[11px] text-slate-400">Trained Models Ready</div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-7">
          <Airfoil3DScene airfoilPoints={naca0012} mode="landing" className="w-full h-[440px]" />
          <p className="mt-2 text-[11px] text-slate-500 font-mono">
            Interactive 3D NACA 0012 geometry preview. Airflow particles on landing are illustrative; launch the
            Simulation Workspace for live PDE-constrained model inference fields.
          </p>
        </div>
      </section>

      {/* Scientific Capabilities & Dataset Provenance */}
      <section className="max-w-7xl mx-auto px-6 py-10 border-t border-slate-800/70 grid md:grid-cols-4 gap-5">
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <FlaskConical className="text-cyan-400 mb-3" size={20} />
          <h3 className="text-sm font-semibold text-white mb-1.5">Verified PDE Residuals</h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Exact PyTorch autograd derivatives enforce continuity and momentum conservation in float32 precision
            with chain-rule scaling.
          </p>
        </div>
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <Database className="text-blue-400 mb-3" size={20} />
          <h3 className="text-sm font-semibold text-white mb-1.5">
            {datasetCount} Audited Datasets
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            SHA-256 verified AirfRANS, Raissi Burgers &amp; Cylinder Wake, Ghia (1982) Cavity, UIUC Airfoils, and
            11 NASA NACA 0012 files.
          </p>
        </div>
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <CheckCircle2 className="text-emerald-400 mb-3" size={20} />
          <h3 className="text-sm font-semibold text-white mb-1.5">Condition-Matched Validation</h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Separates CFD simulations, analytical benchmarks, and NASA wind-tunnel data while reporting model
            envelope limits honestly.
          </p>
        </div>
        <div className="p-5 rounded-lg border border-slate-800 bg-[#0b1224]">
          <ShieldCheck className="text-amber-400 mb-3" size={20} />
          <h3 className="text-sm font-semibold text-white mb-1.5">Full MLOps &amp; Security</h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Argon2 auth, RBAC training workers, SSE progress streaming, SQLite/SQLAlchemy registry, and
            PDF/CSV/VTK report exports.
          </p>
        </div>
      </section>

      <footer className="max-w-7xl mx-auto px-6 py-6 border-t border-slate-900 text-xs text-slate-500 flex flex-wrap justify-between gap-2">
        <span>AeroTwin — Infotact Solutions Data Science &amp; ML Internship Project (Yash Kanzariya)</span>
        <span className="font-mono">
          Hardware: {telemetry?.hardware?.gpus?.[0]?.name || "CPU / CUDA Auto"}
        </span>
      </footer>
    </div>
  );
}
