import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NeuroEarly AI — Proactive Brain Wellness & Multimodal Early Detection",
  description:
    "Uplifting, interactive multimodal AI companion for early brain wellness screening, voice & motor kinematics, memory games, and explainable care guidance.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen text-slate-800 antialiased selection:bg-emerald-500/20">
        {children}
      </body>
    </html>
  );
}
