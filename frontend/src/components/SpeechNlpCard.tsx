"use client";

import React, { useRef, useState } from "react";
import { BookOpen, Mic, MicOff, Sparkles } from "lucide-react";

interface SpeechNlpCardProps {
  transcript: string;
  setTranscript: (t: string) => void;
  speechNlpResult: any;
  onAnalyze: (transcript: string, durationSec: number, preset?: string) => void;
}

export default function SpeechNlpCard({
  transcript,
  setTranscript,
  speechNlpResult,
  onAnalyze,
}: SpeechNlpCardProps) {
  const [isListening, setIsListening] = useState(false);
  const [listenDuration, setListenDuration] = useState(18);
  const recognitionRef = useRef<any>(null);
  const startTimeRef = useRef<number>(0);

  const toggleLiveSpeechToText = () => {
    const SpeechRecognitionAPI =
      (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

    if (!SpeechRecognitionAPI) {
      alert(
        "Live Speech-to-Text requires Chrome or Edge. You can also type your description or click a simulation button!"
      );
      return;
    }

    if (isListening && recognitionRef.current) {
      recognitionRef.current.stop();
      setIsListening(false);
      const elapsed = Math.max(4, Math.round((performance.now() - startTimeRef.current) / 1000));
      setListenDuration(elapsed);
      return;
    }

    const rec = new SpeechRecognitionAPI();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    startTimeRef.current = performance.now();

    let finalTranscript = "";
    rec.onresult = (event: any) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        if (event.results[i].isFinal) finalTranscript += event.results[i][0].transcript + " ";
        else interim += event.results[i][0].transcript;
      }
      setTranscript((finalTranscript + interim).trim());
    };
    rec.onerror = () => setIsListening(false);
    rec.onend = () => {
      setIsListening(false);
      const elapsed = Math.max(4, Math.round((performance.now() - startTimeRef.current) / 1000));
      setListenDuration(elapsed);
    };

    recognitionRef.current = rec;
    setIsListening(true);
    rec.start();
  };

  return (
    <section className="rounded-2xl border border-amber-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-2.5">
          <div className="flex items-center gap-2">
            <div className="p-2 rounded-xl bg-amber-100 text-amber-700">
              <BookOpen className="h-5 w-5" />
            </div>
            <div>
              <span className="text-[10px] font-extrabold uppercase tracking-wider text-amber-700">
                Innovation 1 • Picture-Description NLP (MCI Biomarker)
              </span>
              <h2 className="text-sm font-extrabold text-slate-900">
                15s Scene Description & Lexical Fluency
              </h2>
            </div>
          </div>
          {speechNlpResult && (
            <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300">
              ✓ {speechNlpResult.biomarkers.matched_scene_units} Units
            </span>
          )}
        </div>

        {/* Classic Adapted Neurological Kitchen Scene SVG Illustration */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-2.5">
          <div className="rounded-xl border border-amber-200 bg-gradient-to-b from-sky-50 to-amber-50/40 p-2 flex flex-col items-center justify-center">
            <svg viewBox="0 0 260 155" className="w-full h-32 rounded-lg bg-white border border-amber-100">
              {/* Window + Sun + Tree */}
              <rect x="145" y="10" width="95" height="58" rx="4" fill="#e0f2fe" stroke="#38bdf8" strokeWidth="2" />
              <circle cx="222" cy="26" r="9" fill="#fbbf24" />
              <circle cx="170" cy="48" r="14" fill="#34d399" />
              <rect x="167" y="56" width="6" height="12" fill="#92400e" />
              <line x1="192" y1="10" x2="192" y2="68" stroke="#38bdf8" strokeWidth="2" />
              {/* Sink & Overflowing Water */}
              <rect x="140" y="90" width="105" height="56" rx="4" fill="#f1f5f9" stroke="#64748b" strokeWidth="2" />
              <rect x="160" y="90" width="48" height="12" fill="#38bdf8" />
              <path d="M172 102 Q165 125 155 148 L195 148 Q192 125 186 102 Z" fill="#60a5fa" opacity="0.7" />
              <ellipse cx="175" cy="148" rx="34" ry="5" fill="#38bdf8" opacity="0.8" />
              {/* Mother Drying Dish */}
              <circle cx="218" cy="70" r="10" fill="#fed7aa" stroke="#9a3412" strokeWidth="1.5" />
              <path d="M206 82 L230 82 L234 115 L202 115 Z" fill="#10b981" />
              <ellipse cx="195" cy="87" rx="7" ry="4" fill="#ffffff" stroke="#475569" strokeWidth="1.5" />
              {/* Cabinet & Cookie Jar */}
              <rect x="14" y="12" width="98" height="44" rx="4" fill="#fef3c7" stroke="#d97706" strokeWidth="2" />
              <rect x="46" y="24" width="26" height="26" rx="5" fill="#f59e0b" stroke="#92400e" strokeWidth="1.5" />
              <text x="49" y="40" fontSize="7" fontWeight="bold" fill="#fff">COOKIE</text>
              {/* Boy on Tipping Stool */}
              <circle cx="66" cy="74" r="9" fill="#fed7aa" stroke="#9a3412" strokeWidth="1.5" />
              <rect x="57" y="84" width="18" height="22" rx="3" fill="#0284c7" />
              <line x1="60" y1="84" x2="55" y2="52" stroke="#0284c7" strokeWidth="4" strokeLinecap="round" />
              {/* Tipping Stool */}
              <g transform="rotate(-14 66 122)">
                <rect x="48" y="110" width="36" height="6" fill="#b45309" />
                <line x1="54" y1="116" x2="50" y2="145" stroke="#92400e" strokeWidth="3.5" />
                <line x1="78" y1="116" x2="82" y2="145" stroke="#92400e" strokeWidth="3.5" />
              </g>
              {/* Girl Laughing & Reaching */}
              <circle cx="28" cy="96" r="8" fill="#fed7aa" stroke="#9a3412" strokeWidth="1.5" />
              <path d="M20 106 L36 106 L40 135 L16 135 Z" fill="#ec4899" />
              <line x1="34" y1="108" x2="48" y2="92" stroke="#ec4899" strokeWidth="3.5" strokeLinecap="round" />
            </svg>
            <span className="text-[10px] font-bold text-amber-900 mt-1">
              Describe everything happening in this kitchen scene!
            </span>
          </div>

          <div className="flex flex-col justify-between gap-2">
            <textarea
              value={transcript}
              onChange={(e) => setTranscript(e.target.value)}
              rows={4}
              placeholder="Click 'Speak Description' or type what you see in the kitchen scene..."
              className="w-full rounded-xl border border-amber-200 bg-amber-50/30 p-2 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-amber-400"
            />
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                onClick={toggleLiveSpeechToText}
                className={`flex items-center gap-1 text-[11px] px-2.5 py-1.5 rounded-xl font-bold transition ${
                  isListening
                    ? "bg-rose-500 text-white animate-pulse"
                    : "bg-amber-500 hover:bg-amber-600 text-white"
                }`}
              >
                {isListening ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                {isListening ? "Stop Dictation" : "Speak Description"}
              </button>
              <button
                onClick={() => onAnalyze(transcript, listenDuration)}
                className="text-[11px] px-2.5 py-1.5 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-bold"
              >
                Analyze NLP
              </button>
            </div>
            <div className="flex flex-wrap gap-1">
              <button
                onClick={() => onAnalyze("", 18, "healthy")}
                className="text-[10px] px-2 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 font-bold"
              >
                🧪 Sim Healthy Speech
              </button>
              <button
                onClick={() => onAnalyze("", 26, "alzheimers_mci")}
                className="text-[10px] px-2 py-1 rounded-lg bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 font-bold"
              >
                🧪 Sim Early MCI Anomia
              </button>
            </div>
          </div>
        </div>

        {speechNlpResult && (
          <div className="grid grid-cols-4 gap-1.5 mb-2.5">
            {[
              { label: "Idea Density", val: `${speechNlpResult.biomarkers.idea_density_pct}%`, norm: ">= 66%" },
              { label: "Vocab (TTR)", val: `${speechNlpResult.biomarkers.lexical_richness_ttr_pct}%`, norm: "> 62%" },
              { label: "Filler Pauses", val: `${speechNlpResult.biomarkers.disfluency_filler_pct}%`, norm: "< 5%" },
              { label: "Vague Pronouns", val: `${speechNlpResult.biomarkers.vague_pronoun_ratio_pct}%`, norm: "< 14%" },
            ].map((m, i) => (
              <div key={i} className="bg-slate-50 border border-slate-200 rounded-xl p-1.5">
                <div className="text-[10px] font-semibold text-slate-500">{m.label}</div>
                <div className="text-xs font-extrabold text-slate-900">{m.val}</div>
                <div className="text-[9px] text-amber-700 font-medium">Goal: {m.norm}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {speechNlpResult && (
        <div className="text-xs text-slate-700 bg-amber-50/80 border border-amber-200 rounded-xl p-2.5">
          <span className="font-bold text-amber-900">🗣️ Linguistic NLP Insight: </span>
          {speechNlpResult.interpretation}
        </div>
      )}
    </section>
  );
}
