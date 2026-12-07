"use client";

import React from "react";

interface VisitRecord {
  visit_label: string;
  disease_risks: Record<string, number>;
  confidence_score: number;
}

export default function LongitudinalTrendChart({ visits }: { visits: VisitRecord[] }) {
  if (!visits || visits.length === 0) return null;

  const w = 640;
  const h = 210;
  const padL = 44;
  const padR = 24;
  const padT = 20;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const xPos = (idx: number) =>
    visits.length === 1 ? padL + plotW / 2 : padL + (idx / (visits.length - 1)) * plotW;
  const yPos = (pct: number) => padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

  const series = [
    { key: "healthy", label: "Optimal Wellness", color: "#10b981" },
    { key: "alzheimers_mci", label: "Early MCI / AD", color: "#f59e0b" },
    { key: "parkinsons", label: "Parkinson's", color: "#0284c7" },
    { key: "ms", label: "Multiple Sclerosis", color: "#6366f1" },
  ];

  return (
    <div className="rounded-xl border border-emerald-200 bg-gradient-to-b from-white to-emerald-50/30 p-3.5 mb-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="text-xs font-extrabold text-slate-800">
          📈 Longitudinal Multimodal Biomarker Trajectory ({visits.length} Visits)
        </span>
        <div className="flex flex-wrap gap-3 text-[11px] font-bold">
          {series.map((s) => (
            <span key={s.key} className="flex items-center gap-1.5 text-slate-700">
              <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-52">
        {/* Horizontal Grid Lines (0%, 25%, 50%, 75%, 100%) */}
        {[0, 25, 50, 75, 100].map((tick) => {
          const y = yPos(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {tick}%
              </text>
            </g>
          );
        })}

        {/* Plot each disease trajectory */}
        {series.map((s) => {
          const pts = visits.map((v, i) => `${xPos(i)},${yPos(v.disease_risks[s.key] || 0)}`).join(" ");
          return (
            <g key={s.key}>
              {visits.length > 1 && (
                <polyline fill="none" stroke={s.color} strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" points={pts} />
              )}
              {visits.map((v, i) => {
                const val = v.disease_risks[s.key] || 0;
                const cx = xPos(i);
                const cy = yPos(val);
                return (
                  <g key={i}>
                    <circle cx={cx} cy={cy} r="4.5" fill={s.color} stroke="#ffffff" strokeWidth="1.5" />
                    {val >= 25 && (
                      <text x={cx} y={cy - 8} textAnchor="middle" fontSize="9.5" fontWeight="bold" fill={s.color}>
                        {val.toFixed(0)}%
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          );
        })}

        {/* X-Axis Visit Labels */}
        {visits.map((v, i) => (
          <text key={i} x={xPos(i)} y={h - 10} textAnchor="middle" fontSize="10" fontWeight="bold" fill="#334155">
            {v.visit_label.length > 22 ? v.visit_label.slice(0, 22) + "…" : v.visit_label}
          </text>
        ))}
      </svg>
    </div>
  );
}
