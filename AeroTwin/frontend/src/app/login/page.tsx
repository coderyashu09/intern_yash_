"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import { Lock, UserPlus } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";

export default function LoginPage() {
  const router = useRouter();
  const { setAuth } = useAuthStore();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setSuccess("");
    setLoading(true);
    try {
      if (mode === "register") {
        await apiFetch("/api/v1/auth/register", {
          method: "POST",
          body: JSON.stringify({ username, email, full_name: fullName, password }),
        });
        setSuccess("Account registered. Please sign in.");
        setMode("login");
      } else {
        const res = await apiFetch("/api/v1/auth/login", {
          method: "POST",
          body: JSON.stringify({ username, password }),
        });
        setAuth(res.access_token, res.user);
        router.push("/dashboard");
      }
    } catch (err: any) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-[calc(100vh-3.5rem)] flex items-center justify-center px-4 py-12">
      <div className="w-full max-w-md rounded-xl border border-slate-800 bg-[#0b1224] p-7 space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-white">
              {mode === "login" ? "Sign In to AeroTwin" : "Create Researcher Account"}
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Argon2-secured authentication &amp; RBAC workspace access
            </p>
          </div>
          {mode === "login" ? <Lock className="text-cyan-400" size={22} /> : <UserPlus className="text-cyan-400" size={22} />}
        </div>

        <div className="grid grid-cols-2 gap-2 p-1 rounded bg-slate-900 border border-slate-800 text-xs">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={`py-1.5 rounded font-medium ${mode === "login" ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400"}`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => setMode("register")}
            className={`py-1.5 rounded font-medium ${mode === "register" ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400"}`}
          >
            Register
          </button>
        </div>

        {error && (
          <div className="p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-300">
            {error}
          </div>
        )}
        {success && (
          <div className="p-3 rounded border border-emerald-500/40 bg-emerald-500/10 text-xs text-emerald-300">
            {success}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">Username</label>
            <input
              type="text"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-sm text-white focus:border-cyan-500 outline-none"
              placeholder="researcher_username"
            />
          </div>

          {mode === "register" && (
            <>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Email</label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-sm text-white focus:border-cyan-500 outline-none"
                  placeholder="name@domain.com"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Full Name</label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-sm text-white focus:border-cyan-500 outline-none"
                  placeholder="Optional"
                />
              </div>
            </>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
            <input
              type="password"
              required
              minLength={mode === "register" ? 8 : 1}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-sm text-white focus:border-cyan-500 outline-none"
              placeholder="••••••••"
            />
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2.5 rounded bg-cyan-500 text-slate-950 font-semibold text-sm hover:bg-cyan-400 disabled:opacity-50 transition"
          >
            {loading ? "Authenticating..." : mode === "login" ? "Sign In" : "Create Account"}
          </button>
        </form>
      </div>
    </div>
  );
}
