"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Line } from "@react-three/drei";
import * as THREE from "three";
import { Camera, Layers, Maximize2, Minimize2, RotateCcw } from "lucide-react";

export interface FieldGridData {
  xs: number[];
  ys: number[];
  nx: number;
  ny: number;
  outside_mask: number[];
  ux: number[];
  uy: number[];
  speed: number[];
  p_kinematic: number[];
  nut: number[];
  vorticity: number[];
}

export type FieldName = "speed" | "p_kinematic" | "nut" | "vorticity" | "ux" | "uy";

function viridisColor(t: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  // Scientific blue-cyan-emerald-amber-crimson ramp
  if (c < 0.25) {
    const u = c / 0.25;
    return [0.05 + 0.05 * u, 0.12 + 0.35 * u, 0.35 + 0.45 * u];
  }
  if (c < 0.5) {
    const u = (c - 0.25) / 0.25;
    return [0.10 + 0.05 * u, 0.47 + 0.33 * u, 0.80 - 0.20 * u];
  }
  if (c < 0.75) {
    const u = (c - 0.5) / 0.25;
    return [0.15 + 0.75 * u, 0.80 - 0.05 * u, 0.60 - 0.45 * u];
  }
  const u = (c - 0.75) / 0.25;
  return [0.90 + 0.08 * u, 0.75 - 0.55 * u, 0.15 - 0.05 * u];
}

function ExtrudedAirfoilMesh({
  points,
  surfaceCp,
  wireframe,
  span = 0.35,
}: {
  points: number[][];
  surfaceCp?: number[];
  wireframe?: boolean;
  span?: number;
}) {
  const geom = useMemo(() => {
    if (!points || points.length < 6) return null;
    const shape = new THREE.Shape();
    shape.moveTo(points[0][0] - 0.5, points[0][1]);
    for (let i = 1; i < points.length; i++) {
      shape.lineTo(points[i][0] - 0.5, points[i][1]);
    }
    shape.closePath();

    const extrude = new THREE.ExtrudeGeometry(shape, {
      depth: span,
      bevelEnabled: false,
      curveSegments: 1,
    });
    extrude.translate(0, 0, -span / 2);

    if (surfaceCp && surfaceCp.length > 0) {
      const pos = extrude.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      let minCp = Math.min(...surfaceCp);
      let maxCp = Math.max(...surfaceCp);
      if (Math.abs(maxCp - minCp) < 1e-5) {
        minCp -= 0.5;
        maxCp += 0.5;
      }
      for (let i = 0; i < pos.count; i++) {
        const px = pos.getX(i) + 0.5;
        const py = pos.getY(i);
        let bestIdx = 0;
        let bestD = Infinity;
        for (let j = 0; j < points.length; j++) {
          const dx = px - points[j][0];
          const dy = py - points[j][1];
          const d = dx * dx + dy * dy;
          if (d < bestD) {
            bestD = d;
            bestIdx = j;
          }
        }
        const cpVal = surfaceCp[Math.min(bestIdx, surfaceCp.length - 1)] ?? 0;
        const norm = (cpVal - minCp) / (maxCp - minCp);
        const [r, g, b] = viridisColor(norm);
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
      extrude.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }
    return extrude;
  }, [points, surfaceCp, span]);

  if (!geom) return null;

  return (
    <mesh geometry={geom}>
      <meshStandardMaterial
        vertexColors={Boolean(surfaceCp && surfaceCp.length > 0)}
        color={surfaceCp ? "#ffffff" : "#94a3b8"}
        metalness={0.45}
        roughness={0.35}
        wireframe={wireframe}
      />
    </mesh>
  );
}

function ScientificFieldPlane({
  grid,
  fieldName,
  rangeOverride,
  wireframe,
  onProbe,
}: {
  grid: FieldGridData;
  fieldName: FieldName;
  rangeOverride?: [number, number] | null;
  wireframe?: boolean;
  onProbe?: (info: { x: number; y: number; value: number }) => void;
}) {
  const { geometry, minVal, maxVal } = useMemo(() => {
    const { xs, ys, nx, ny, outside_mask } = grid;
    const raw = grid[fieldName] || grid.speed;
    const outsideVals = raw.filter((_, idx) => outside_mask[idx] === 1);
    let minV = rangeOverride ? rangeOverride[0] : Math.min(...outsideVals);
    let maxV = rangeOverride ? rangeOverride[1] : Math.max(...outsideVals);
    if (!Number.isFinite(minV) || !Number.isFinite(maxV) || Math.abs(maxV - minV) < 1e-8) {
      minV = 0;
      maxV = 1;
    }

    const geom = new THREE.BufferGeometry();
    const positions = new Float32Array(nx * ny * 3);
    const colors = new Float32Array(nx * ny * 3);
    const indices: number[] = [];

    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        positions[k * 3] = xs[i] - 0.5;
        positions[k * 3 + 1] = ys[j];
        positions[k * 3 + 2] = -0.185;
        if (outside_mask[k] === 0) {
          colors[k * 3] = 0.03;
          colors[k * 3 + 1] = 0.05;
          colors[k * 3 + 2] = 0.09;
        } else {
          const norm = (raw[k] - minV) / (maxV - minV);
          const [r, g, b] = viridisColor(norm);
          colors[k * 3] = r;
          colors[k * 3 + 1] = g;
          colors[k * 3 + 2] = b;
        }
      }
    }

    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i;
        const b = a + 1;
        const c = (j + 1) * nx + i;
        const d = c + 1;
        if (outside_mask[a] || outside_mask[b] || outside_mask[c] || outside_mask[d]) {
          indices.push(a, b, d, a, d, c);
        }
      }
    }

    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geom.setIndex(indices);
    return { geometry: geom, minVal: minV, maxVal: maxV };
  }, [grid, fieldName, rangeOverride]);

  return (
    <mesh
      geometry={geometry}
      onClick={(e) => {
        if (!onProbe) return;
        const px = e.point.x + 0.5;
        const py = e.point.y;
        const i = Math.max(0, Math.min(grid.nx - 1, Math.round(((px - grid.xs[0]) / (grid.xs[grid.nx - 1] - grid.xs[0])) * (grid.nx - 1))));
        const j = Math.max(0, Math.min(grid.ny - 1, Math.round(((py - grid.ys[0]) / (grid.ys[grid.ny - 1] - grid.ys[0])) * (grid.ny - 1))));
        const val = (grid[fieldName] || grid.speed)[j * grid.nx + i];
        onProbe({ x: Number(grid.xs[i].toFixed(3)), y: Number(grid.ys[j].toFixed(3)), value: Number(val.toFixed(4)) });
      }}
    >
      <meshBasicMaterial vertexColors side={THREE.DoubleSide} wireframe={wireframe} />
    </mesh>
  );
}

function AdvectedFlowParticles({
  grid,
  playing,
  speedMultiplier = 1.0,
}: {
  grid?: FieldGridData | null;
  playing: boolean;
  speedMultiplier?: number;
}) {
  const count = 240;
  const meshRef = useRef<THREE.Points>(null);

  const initialPositions = useMemo(() => {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      arr[i * 3] = -1.0 + Math.random() * 2.4;
      arr[i * 3 + 1] = -0.65 + Math.random() * 1.3;
      arr[i * 3 + 2] = (Math.random() - 0.5) * 0.25;
    }
    return arr;
  }, []);

  useFrame((_, delta) => {
    if (!playing || !meshRef.current) return;
    const pos = meshRef.current.geometry.attributes.position as THREE.BufferAttribute;
    const dt = Math.min(delta, 0.05) * speedMultiplier;

    for (let i = 0; i < count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);

      if (grid) {
        const px = x + 0.5;
        const ix = Math.floor(((px - grid.xs[0]) / (grid.xs[grid.nx - 1] - grid.xs[0])) * (grid.nx - 1));
        const iy = Math.floor(((y - grid.ys[0]) / (grid.ys[grid.ny - 1] - grid.ys[0])) * (grid.ny - 1));
        if (ix >= 0 && ix < grid.nx && iy >= 0 && iy < grid.ny) {
          const k = iy * grid.nx + ix;
          const u = grid.ux[k] / 60.0;
          const v = grid.uy[k] / 60.0;
          x += (Math.abs(u) > 1e-4 ? u : 0.6) * dt * 0.8;
          y += v * dt * 0.8;
        } else {
          x += 0.8 * dt;
        }
        if (x > 1.5 || Math.abs(y) > 0.78) {
          x = -1.05;
          y = -0.65 + Math.random() * 1.3;
        }
      } else {
        // Illustrative landing-page streamlines around airfoil
        const r2 = x * x + y * y;
        const deflect = Math.exp(-r2 * 5.0) * 0.35 * (y >= 0 ? 1 : -1);
        x += (0.85 + Math.exp(-r2 * 3.0) * 0.25) * dt;
        y += deflect * dt;
        if (x > 1.45) {
          x = -1.25;
          y = -0.55 + Math.random() * 1.1;
        }
      }
      pos.setXYZ(i, x, y, z);
    }
    pos.needsUpdate = true;
  });

  return (
    <points ref={meshRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={initialPositions} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.022} color="#38bdf8" transparent opacity={0.85} />
    </points>
  );
}

function Canvas2DFallback({
  airfoilPoints,
  fieldGrid,
  fieldName,
}: {
  airfoilPoints: number[][];
  fieldGrid?: FieldGridData | null;
  fieldName: FieldName;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#040812";
    ctx.fillRect(0, 0, w, h);

    const xMin = fieldGrid?.xs?.[0] ?? -0.5;
    const xMax = fieldGrid?.xs?.[fieldGrid.nx - 1] ?? 1.8;
    const yMin = fieldGrid?.ys?.[0] ?? -0.8;
    const yMax = fieldGrid?.ys?.[fieldGrid.ny - 1] ?? 0.8;
    const toPx = (x: number) => ((x - xMin) / (xMax - xMin)) * w;
    const toPy = (y: number) => h - ((y - yMin) / (yMax - yMin)) * h;

    if (fieldGrid) {
      const raw = fieldGrid[fieldName] || fieldGrid.speed;
      const valid = raw.filter((_, idx) => fieldGrid.outside_mask[idx] === 1);
      const minV = Math.min(...valid);
      const maxV = Math.max(...valid);
      const span = Math.abs(maxV - minV) > 1e-8 ? maxV - minV : 1;
      const cellW = w / fieldGrid.nx + 1;
      const cellH = h / fieldGrid.ny + 1;
      for (let j = 0; j < fieldGrid.ny; j++) {
        for (let i = 0; i < fieldGrid.nx; i++) {
          const k = j * fieldGrid.nx + i;
          if (fieldGrid.outside_mask[k] === 0) continue;
          const [r, g, b] = viridisColor((raw[k] - minV) / span);
          ctx.fillStyle = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
          ctx.fillRect(toPx(fieldGrid.xs[i]), toPy(fieldGrid.ys[j]) - cellH, cellW, cellH);
        }
      }
    }

    if (airfoilPoints && airfoilPoints.length > 2) {
      ctx.beginPath();
      ctx.moveTo(toPx(airfoilPoints[0][0]), toPy(airfoilPoints[0][1]));
      for (let i = 1; i < airfoilPoints.length; i++) {
        ctx.lineTo(toPx(airfoilPoints[i][0]), toPy(airfoilPoints[i][1]));
      }
      ctx.closePath();
      ctx.fillStyle = "#0f172a";
      ctx.fill();
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }, [airfoilPoints, fieldGrid, fieldName]);

  return <canvas ref={canvasRef} width={960} height={460} className="w-full h-full object-contain" />;
}

export function Airfoil3DScene({
  airfoilPoints,
  surfaceCp,
  fieldGrid,
  fieldName = "speed",
  mode = "simulation",
  onProbe,
  className = "w-full h-[460px]",
}: {
  airfoilPoints: number[][];
  surfaceCp?: number[];
  fieldGrid?: FieldGridData | null;
  fieldName?: FieldName;
  mode?: "landing" | "simulation";
  onProbe?: (info: { x: number; y: number; value: number }) => void;
  className?: string;
}) {
  const [wireframe, setWireframe] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const [use2DFallback, setUse2DFallback] = useState(false);
  const [viewPreset, setViewPreset] = useState<[number, number, number]>([0.3, 0.2, 1.9]);
  const wrapperRef = useRef<HTMLDivElement>(null);
  const controlsRef = useRef<any>(null);

  useEffect(() => {
    try {
      const testCanvas = document.createElement("canvas");
      const gl = testCanvas.getContext("webgl2") || testCanvas.getContext("webgl");
      if (!gl) setUse2DFallback(true);
    } catch {
      setUse2DFallback(true);
    }
  }, []);

  const outlinePts = useMemo(() => {
    if (!airfoilPoints || airfoilPoints.length < 3) return [];
    const pts = airfoilPoints.map(([x, y]) => [x - 0.5, y, 0.19] as [number, number, number]);
    pts.push(pts[0]);
    return pts;
  }, [airfoilPoints]);

  const fieldStats = useMemo(() => {
    if (!fieldGrid) return null;
    const raw = fieldGrid[fieldName] || fieldGrid.speed;
    const valid = raw.filter((_, i) => fieldGrid.outside_mask[i] === 1);
    const min = Math.min(...valid);
    const max = Math.max(...valid);
    return { min, max };
  }, [fieldGrid, fieldName]);

  const unitsMap: Record<FieldName, string> = {
    speed: "m/s",
    ux: "m/s",
    uy: "m/s",
    p_kinematic: "m²/s² (P/ρ)",
    nut: "m²/s",
    vorticity: "1/s",
  };

  const handleScreenshot = () => {
    const canvas = wrapperRef.current?.querySelector("canvas");
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = `aerotwin_${fieldName}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const toggleFullscreen = () => {
    if (!document.fullscreenElement && wrapperRef.current) {
      wrapperRef.current.requestFullscreen?.();
      setFullscreen(true);
    } else {
      document.exitFullscreen?.();
      setFullscreen(false);
    }
  };

  return (
    <div
      ref={wrapperRef}
      className={`relative rounded-lg border border-slate-800 bg-[#040812] overflow-hidden ${
        fullscreen ? "fixed inset-0 z-50 h-screen" : className
      }`}
    >
      {use2DFallback ? (
        <Canvas2DFallback airfoilPoints={airfoilPoints} fieldGrid={fieldGrid} fieldName={fieldName} />
      ) : (
        <Canvas camera={{ position: viewPreset, fov: 42 }} gl={{ preserveDrawingBuffer: true, antialias: true }}>
          <color attach="background" args={["#040812"]} />
          <ambientLight intensity={0.75} />
          <directionalLight position={[3, 4, 5]} intensity={1.2} />
          <directionalLight position={[-3, -2, -3]} intensity={0.4} />

          {fieldGrid && (
            <ScientificFieldPlane
              grid={fieldGrid}
              fieldName={fieldName}
              wireframe={wireframe}
              onProbe={onProbe}
            />
          )}

          <ExtrudedAirfoilMesh points={airfoilPoints} surfaceCp={surfaceCp} wireframe={wireframe} />

          {outlinePts.length > 2 && <Line points={outlinePts} color="#e2e8f0" lineWidth={1.2} />}

          <AdvectedFlowParticles grid={fieldGrid} playing={playing} />

          <OrbitControls
            ref={controlsRef}
            enableDamping
            dampingFactor={0.08}
            minDistance={0.6}
            maxDistance={6.0}
          />
        </Canvas>
      )}

      {/* Top-left scientific provenance badge */}
      <div className="absolute top-3 left-3 pointer-events-none flex flex-col gap-1">
        <span className="px-2 py-1 rounded bg-slate-950/85 border border-slate-700/80 text-[10px] font-mono text-cyan-300">
          {use2DFallback
            ? "2D CANVAS FALLBACK VIEWPORT (NON-WEBGL / LOW-POWER)"
            : mode === "landing"
              ? "ILLUSTRATIVE FLOW PARTICLES (LANDING PREVIEW)"
              : "2D STEADY RANS FIELD IN 3D VIEWPORT (NOT 3D WING CFD)"}
        </span>
      </div>

      {/* Top-right viewport controls */}
      <div className="absolute top-3 right-3 flex flex-wrap gap-1.5 text-[11px]">
        <button
          onClick={() => setUse2DFallback(!use2DFallback)}
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
          title="Toggle 2D Canvas fallback for low-power devices"
        >
          <Layers size={12} /> {use2DFallback ? "3D WebGL" : "2D Canvas"}
        </button>
        <button
          onClick={() => setViewPreset([0, 0, 2.2])}
          className="px-2 py-1 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
        >
          Side
        </button>
        <button
          onClick={() => setViewPreset([0, 2.2, 0.01])}
          className="px-2 py-1 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
        >
          Top
        </button>
        <button
          onClick={() => setWireframe(!wireframe)}
          className={`px-2 py-1 rounded border ${
            wireframe ? "bg-cyan-500/20 border-cyan-400 text-cyan-300" : "bg-slate-900/85 border-slate-700 text-slate-300"
          }`}
        >
          Wireframe
        </button>
        <button
          onClick={() => setPlaying(!playing)}
          className="px-2 py-1 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
        >
          {playing ? "Pause Flow" : "Play Flow"}
        </button>
        <button
          onClick={() => controlsRef.current?.reset()}
          className="p-1.5 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
          title="Reset camera"
        >
          <RotateCcw size={13} />
        </button>
        <button
          onClick={handleScreenshot}
          className="p-1.5 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
          title="Export PNG screenshot"
        >
          <Camera size={13} />
        </button>
        <button
          onClick={toggleFullscreen}
          className="p-1.5 rounded bg-slate-900/85 border border-slate-700 text-slate-300 hover:text-cyan-300"
          title="Toggle fullscreen"
        >
          {fullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
        </button>
      </div>

      {/* Bottom color legend */}
      {fieldStats && (
        <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between gap-4 pointer-events-none">
          <div className="px-2.5 py-1.5 rounded bg-slate-950/90 border border-slate-800 flex items-center gap-3 text-[11px] font-mono">
            <span className="text-slate-300">
              {fieldName} ({unitsMap[fieldName]})
            </span>
            <span className="text-blue-300">{fieldStats.min.toFixed(3)}</span>
            <div className="w-28 h-2.5 rounded bg-gradient-to-r from-[#0d2f8f] via-[#22d3ee] to-[#f43f5e]" />
            <span className="text-rose-300">{fieldStats.max.toFixed(3)}</span>
          </div>
          {mode === "simulation" && (
            <div className="hidden sm:block px-2 py-1 rounded bg-slate-950/85 border border-slate-800 text-[10px] text-slate-400">
              Click field to probe (x, y, value)
            </div>
          )}
        </div>
      )}
    </div>
  );
}
