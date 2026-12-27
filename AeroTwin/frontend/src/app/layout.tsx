import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "AeroTwin — Physics-Informed Aerodynamic Digital Twin",
  description:
    "Scientific AI engineering platform for Physics-Informed Neural Networks, AirfRANS steady RANS surrogates, and NASA aerodynamic validation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#050914] text-slate-200 antialiased">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
