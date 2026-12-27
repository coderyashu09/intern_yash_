"use client";

import React, { useEffect, useRef } from "react";

interface PlotlyChartProps {
  data: any[];
  layout?: Record<string, any>;
  config?: Record<string, any>;
  className?: string;
}

export function PlotlyChart({ data, layout = {}, config = {}, className = "w-full h-80" }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let mounted = true;
    let plotlyLib: any = null;

    async function render() {
      if (!containerRef.current) return;
      const mod = await import("plotly.js-dist-min");
      plotlyLib = mod.default || mod;
      if (!mounted || !containerRef.current) return;

      const mergedLayout = {
        paper_bgcolor: "rgba(11, 18, 36, 0)",
        plot_bgcolor: "#070c1a",
        font: { color: "#cbd5e1", family: "Inter, sans-serif", size: 11 },
        margin: { l: 55, r: 24, t: 38, b: 44 },
        xaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155", ...(layout.xaxis || {}) },
        yaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155", ...(layout.yaxis || {}) },
        ...layout,
      };
      const mergedConfig = { responsive: true, displaylogo: false, ...config };
      await plotlyLib.newPlot(containerRef.current, data, mergedLayout, mergedConfig);
    }

    render();
    return () => {
      mounted = false;
      if (plotlyLib && containerRef.current) {
        plotlyLib.purge(containerRef.current);
      }
    };
  }, [data, layout, config]);

  return <div ref={containerRef} className={className} />;
}
