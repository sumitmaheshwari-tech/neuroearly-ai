"use client";

import React, { useState } from "react";
import { SlidersHorizontal } from "lucide-react";

interface CounterfactualProps {
  activeBranches: {
    voice: any;
    motor: any;
    cognitive: any;
    speech_nlp: any;
    oculomotor: any;
    mri: any;
  };
  onSimulateSubset: (included: Record<string, boolean>) => void;
}

export default function CounterfactualSimulator({
  activeBranches,
  onSimulateSubset,
}: CounterfactualProps) {
  const [toggles, setToggles] = useState<Record<string, boolean>>({
    voice: !!activeBranches.voice,
    motor: !!activeBranches.motor,
    cognitive: !!activeBranches.cognitive,
    speech_nlp: !!activeBranches.speech_nlp,
    oculomotor: !!activeBranches.oculomotor,
    mri: !!activeBranches.mri,
  });

  const handleToggle = (key: string) => {
    const next = { ...toggles, [key]: !toggles[key] };
    // Ensure at least 1 active modality remains checked
    const activeCount = Object.entries(next).filter(([k, v]) => v && (activeBranches as any)[k]).length;
    if (activeCount === 0) return;
    setToggles(next);
    onSimulateSubset(next);
  };

  const mods = [
    { key: "voice", label: "🎙️ Acoustic Voice" },
    { key: "motor", label: "✍️ Spiral & Tap" },
    { key: "cognitive", label: "🧩 Memory & Speed" },
    { key: "speech_nlp", label: "🗣️ Speech NLP" },
    { key: "oculomotor", label: "👁️ Eye-Tracking" },
    { key: "mri", label: "🧠 Brain MRI" },
  ];

  return (
    <div className="rounded-2xl border border-teal-200 bg-teal-50/50 p-4 shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-teal-700" />
          <span className="text-xs font-extrabold text-teal-950">
            Interactive &quot;What-If&quot; Missing-Modality Counterfactual Simulator
          </span>
        </div>
        <span className="text-[11px] text-teal-700 font-semibold">
          Toggle any modality ON/OFF to see live Centered-LLR Gated Fusion & Uncertainty adapt!
        </span>
      </div>

      <div className="flex flex-wrap gap-2">
        {mods.map((m) => {
          const available = !!(activeBranches as any)[m.key];
          const checked = available && toggles[m.key];
          return (
            <button
              key={m.key}
              disabled={!available}
              onClick={() => handleToggle(m.key)}
              className={`text-xs px-3 py-1.5 rounded-xl border font-bold transition ${
                !available
                  ? "bg-slate-100 border-slate-200 text-slate-400 cursor-not-allowed"
                  : checked
                  ? "bg-teal-600 border-teal-600 text-white shadow-2xs"
                  : "bg-white border-teal-300 text-teal-800 hover:bg-teal-100/60"
              }`}
            >
              {checked ? "✓ " : "+ "}
              {m.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
