"use client";

import React, { useState } from "react";
import Link from "next/link";
import { apiFetch } from "@/lib/api";
import { useAuthStore } from "@/lib/auth-store";

export default function ProfilePage() {
  const { user, token, setAuth } = useAuthStore();
  const [fullName, setFullName] = useState(user?.full_name || "");
  const [msg, setMsg] = useState("");

  if (!user) {
    return (
      <div className="p-6 max-w-2xl mx-auto">
        <div className="p-6 rounded-lg border border-slate-800 bg-[#0b1224] text-sm space-y-3">
          <div>Sign in to view or update your profile settings.</div>
          <Link href="/login" className="inline-block px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold text-xs">
            Sign In
          </Link>
        </div>
      </div>
    );
  }

  async function handleSave(e: React.FormEvent) {
    e.preventDefault();
    setMsg("");
    try {
      await apiFetch(`/api/v1/users/me/profile?full_name=${encodeURIComponent(fullName)}`, {
        method: "PUT",
      });
      if (token && user) {
        setAuth(token, { ...user, full_name: fullName });
      }
      setMsg("Profile updated.");
    } catch (err: any) {
      setMsg(`Error: ${err.message}`);
    }
  }

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-5">
      <h1 className="text-2xl font-bold text-white">User Profile &amp; Settings</h1>
      <form onSubmit={handleSave} className="p-5 rounded-lg border border-slate-800 bg-[#0b1224] space-y-4 text-xs">
        <div>
          <span className="text-slate-400">Username: </span>
          <span className="font-mono text-white">{user.username}</span>
        </div>
        <div>
          <span className="text-slate-400">Email: </span>
          <span className="font-mono text-white">{user.email}</span>
        </div>
        <div>
          <span className="text-slate-400">Roles: </span>
          <span className="font-mono text-cyan-300">{user.roles.join(", ")}</span>
        </div>
        <div>
          <label className="block text-slate-300 mb-1">Full Name</label>
          <input
            type="text"
            value={fullName}
            onChange={(e) => setFullName(e.target.value)}
            className="w-full px-3 py-2 rounded bg-slate-950 border border-slate-800 text-white"
          />
        </div>
        {msg && <div className="text-cyan-300">{msg}</div>}
        <button type="submit" className="px-4 py-2 rounded bg-cyan-500 text-slate-950 font-semibold">
          Save Profile
        </button>
      </form>
    </div>
  );
}
