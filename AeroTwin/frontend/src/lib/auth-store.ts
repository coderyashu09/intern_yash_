"use client";

import { create } from "zustand";

export interface UserInfo {
  id: number;
  username: string;
  email: string;
  full_name: string;
  roles: string[];
}

interface AuthState {
  token: string | null;
  user: UserInfo | null;
  setAuth: (token: string, user: UserInfo) => void;
  clearAuth: () => void;
  hydrate: () => void;
}

export const useAuthStore = create<AuthState>((set) => ({
  token: null,
  user: null,
  setAuth: (token, user) => {
    if (typeof window !== "undefined") {
      localStorage.setItem("aerotwin_token", token);
      localStorage.setItem("aerotwin_user", JSON.stringify(user));
    }
    set({ token, user });
  },
  clearAuth: () => {
    if (typeof window !== "undefined") {
      localStorage.removeItem("aerotwin_token");
      localStorage.removeItem("aerotwin_user");
    }
    set({ token: null, user: null });
  },
  hydrate: () => {
    if (typeof window === "undefined") return;
    const t = localStorage.getItem("aerotwin_token");
    const u = localStorage.getItem("aerotwin_user");
    if (t && u) {
      try {
        set({ token: t, user: JSON.parse(u) });
      } catch {
        localStorage.removeItem("aerotwin_token");
        localStorage.removeItem("aerotwin_user");
      }
    }
  },
}));
