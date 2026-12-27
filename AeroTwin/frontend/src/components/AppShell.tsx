"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  Cpu,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  History,
  Layers,
  LogIn,
  LogOut,
  Menu,
  Shield,
  User,
  Wind,
  X,
} from "lucide-react";
import { useAuthStore } from "@/lib/auth-store";

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});

const NAV_GROUPS = [
  {
    label: "Core Platform",
    items: [
      { href: "/", label: "Overview", icon: Compass },
      { href: "/dashboard", label: "Dashboard", icon: Gauge },
      { href: "/simulate", label: "Aero Simulation", icon: Wind },
      { href: "/airfoils", label: "Airfoil Explorer", icon: Layers },
    ],
  },
  {
    label: "PINN Laboratories",
    items: [
      { href: "/labs/burgers", label: "Burgers 1D PINN", icon: Activity },
      { href: "/labs/cylinder", label: "Cylinder Wake PINN", icon: FlaskConical },
      { href: "/labs/cavity", label: "Lid-Driven Cavity", icon: Cpu },
    ],
  },
  {
    label: "Validation & MLOps",
    items: [
      { href: "/validation/nasa", label: "NASA Validation", icon: BarChart3 },
      { href: "/datasets", label: "Datasets & EDA", icon: Database },
      { href: "/models", label: "Model Comparison", icon: Activity },
      { href: "/experiments", label: "Experiments", icon: History },
      { href: "/reports", label: "Report Center", icon: FileText },
      { href: "/docs", label: "Documentation", icon: BookOpen },
    ],
  },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { user, hydrate, clearAuth } = useAuthStore();
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    hydrate();
  }, [hydrate]);

  const isLanding = pathname === "/";
  const isAdmin = user?.roles?.includes("admin");

  return (
    <QueryClientProvider client={queryClient}>
      <div className="min-h-screen flex flex-col bg-[#050914] text-slate-200">
        {/* Top Engineering Header */}
        <header className="sticky top-0 z-40 h-14 border-b border-slate-800/80 bg-[#070c1a]/95 backdrop-blur px-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            {!isLanding && (
              <button
                onClick={() => setMobileOpen(!mobileOpen)}
                className="lg:hidden p-1.5 rounded border border-slate-700 text-slate-300 hover:text-cyan-300"
                aria-label="Toggle menu"
              >
                {mobileOpen ? <X size={18} /> : <Menu size={18} />}
              </button>
            )}
            <Link href="/" className="flex items-center gap-2.5">
              <div className="w-7 h-7 rounded bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center text-slate-950 font-bold text-xs tracking-tighter">
                AT
              </div>
              <div>
                <span className="font-semibold tracking-wide text-white">AeroTwin</span>
                <span className="hidden sm:inline-block ml-2 text-[11px] font-mono uppercase tracking-widest text-cyan-400/90">
                  PINN Digital Twin
                </span>
              </div>
            </Link>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <Link
              href="/simulate"
              className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-cyan-500/15 border border-cyan-500/40 text-cyan-300 hover:bg-cyan-500/25 transition"
            >
              <Wind size={14} /> Workspace
            </Link>
            {user ? (
              <div className="flex items-center gap-2">
                <Link
                  href="/profile"
                  className="flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-slate-800 bg-slate-900/70 hover:border-slate-700"
                >
                  <User size={14} className="text-cyan-400" />
                  <span className="font-medium text-slate-200">{user.username}</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 font-mono">
                    {user.roles[0] || "user"}
                  </span>
                </Link>
                {isAdmin && (
                  <Link
                    href="/admin"
                    className="flex items-center gap-1 px-2.5 py-1.5 rounded border border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20"
                  >
                    <Shield size={14} /> Admin
                  </Link>
                )}
                <button
                  onClick={() => clearAuth()}
                  className="p-1.5 rounded border border-slate-800 text-slate-400 hover:text-rose-400 hover:border-rose-500/40"
                  title="Log out"
                >
                  <LogOut size={15} />
                </button>
              </div>
            ) : (
              <Link
                href="/login"
                className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-800 border border-slate-700 text-slate-200 hover:border-cyan-400/50"
              >
                <LogIn size={14} /> Sign In
              </Link>
            )}
          </div>
        </header>

        <div className="flex flex-1">
          {!isLanding && (
            <aside
              className={`${
                mobileOpen ? "fixed inset-y-14 left-0 z-30 block" : "hidden"
              } lg:block w-60 shrink-0 border-r border-slate-800/80 bg-[#070b18] overflow-y-auto p-3`}
            >
              <nav className="space-y-5">
                {NAV_GROUPS.map((grp) => (
                  <div key={grp.label}>
                    <div className="px-2.5 mb-1.5 text-[10px] font-mono uppercase tracking-widest text-slate-500">
                      {grp.label}
                    </div>
                    <div className="space-y-0.5">
                      {grp.items.map((item) => {
                        const Icon = item.icon;
                        const active = pathname === item.href;
                        return (
                          <Link
                            key={item.href}
                            href={item.href}
                            onClick={() => setMobileOpen(false)}
                            className={`flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium transition ${
                              active
                                ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                                : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/80"
                            }`}
                          >
                            <Icon size={15} />
                            <span>{item.label}</span>
                          </Link>
                        );
                      })}
                    </div>
                  </div>
                ))}

                <div>
                  <div className="px-2.5 mb-1.5 text-[10px] font-mono uppercase tracking-widest text-slate-500">
                    Account & Admin
                  </div>
                  <div className="space-y-0.5">
                    <Link
                      href="/profile"
                      onClick={() => setMobileOpen(false)}
                      className={`flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium ${
                        pathname === "/profile"
                          ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                          : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/80"
                      }`}
                    >
                      <User size={15} />
                      <span>Profile & Settings</span>
                    </Link>
                    <Link
                      href="/admin"
                      onClick={() => setMobileOpen(false)}
                      className={`flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium ${
                        pathname === "/admin"
                          ? "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                          : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/80"
                      }`}
                    >
                      <Shield size={15} />
                      <span>Admin & MLOps</span>
                    </Link>
                  </div>
                </div>
              </nav>
            </aside>
          )}

          <main className="flex-1 min-w-0 overflow-x-hidden">{children}</main>
        </div>
      </div>
    </QueryClientProvider>
  );
}
