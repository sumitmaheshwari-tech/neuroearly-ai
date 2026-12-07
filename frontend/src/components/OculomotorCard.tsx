"use client";

import React, { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Eye, Play } from "lucide-react";

interface OculomotorCardProps {
  oculoInput: {
    blink_rate_per_min: number;
    saccade_latency_ms: number;
    smooth_pursuit_error_px: number;
    facial_symmetry_pct: number;
  };
  setOculoInput: (val: any) => void;
  oculomotorResult: any;
  onAnalyze: (payload: any, preset?: string) => void;
}

export default function OculomotorCard({
  oculoInput,
  setOculoInput,
  oculomotorResult,
  onAnalyze,
}: OculomotorCardProps) {
  // Interactive 5-slot Saccadic Visual Reflex Game
  const [gameActive, setGameActive] = useState(false);
  const [activeSlot, setActiveSlot] = useState<number>(2);
  const [round, setRound] = useState<number>(0);
  const [latencies, setLatencies] = useState<number[]>([]);
  const jumpTimeRef = useRef<number>(0);

  // Privacy-First Local Browser Webcam Blink Monitor (zero video leaves browser!)
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [camActive, setCamActive] = useState(false);
  const [blinkCount, setBlinkCount] = useState(0);
  const camStartRef = useRef<number>(0);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const startSaccadeTest = () => {
    setLatencies([]);
    setRound(1);
    const nextSlot = Math.floor(Math.random() * 5);
    setActiveSlot(nextSlot);
    jumpTimeRef.current = performance.now();
    setGameActive(true);
  };

  const handleTargetHit = (slotIdx: number) => {
    if (!gameActive || slotIdx !== activeSlot) return;
    const rt = Math.max(120, Math.min(Math.round(performance.now() - jumpTimeRef.current), 1100));
    const updated = [...latencies, rt];
    setLatencies(updated);

    if (round >= 6) {
      setGameActive(false);
      const meanLat = Math.round(updated.reduce((a, b) => a + b, 0) / updated.length);
      const jitter = Math.round(
        Math.sqrt(updated.reduce((acc, v) => acc + (v - meanLat) ** 2, 0) / updated.length) / 3.5
      );
      const nextPayload = {
        ...oculoInput,
        saccade_latency_ms: meanLat,
        smooth_pursuit_error_px: Math.max(6, Math.min(60, jitter + 7)),
      };
      setOculoInput(nextPayload);
      onAnalyze(nextPayload);
    } else {
      let nextSlot = Math.floor(Math.random() * 5);
      if (nextSlot === activeSlot) nextSlot = (nextSlot + 2) % 5;
      setActiveSlot(nextSlot);
      setRound(round + 1);
      jumpTimeRef.current = performance.now();
    }
  };

  const toggleWebcamPrivacyPreview = async () => {
    if (camActive) {
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
      setCamActive(false);
      const mins = Math.max((performance.now() - camStartRef.current) / 60000, 0.12);
      if (blinkCount > 0) {
        const rate = Math.min(35, Math.max(3, Math.round((blinkCount / mins) * 10) / 10));
        setOculoInput({ ...oculoInput, blink_rate_per_min: rate });
      }
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 240, height: 180 } });
      streamRef.current = stream;
      setCamActive(true);
      setBlinkCount(0);
      camStartRef.current = performance.now();
      setTimeout(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      }, 60);
    } catch {
      alert("Webcam not available — you can still play the Saccadic Eye-Tracking Reflex Test or use the simulation buttons!");
    }
  };

  return (
    <section className="rounded-2xl border border-cyan-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-2.5">
          <div className="flex items-center gap-2">
            <div className="p-2 rounded-xl bg-cyan-100 text-cyan-700">
              <Eye className="h-5 w-5" />
            </div>
            <div>
              <span className="text-[10px] font-extrabold uppercase tracking-wider text-cyan-700">
                Innovation 2 • Privacy-First Oculomotor & Blink Biomarkers
              </span>
              <h2 className="text-sm font-extrabold text-slate-900">
                Saccadic Eye-Tracking & Blink Cadence
              </h2>
            </div>
          </div>
          <button
            onClick={() => onAnalyze(oculoInput)}
            className="text-[11px] px-3 py-1.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold"
          >
            Evaluate Eye Metrics
          </button>
        </div>

        {/* Interactive Saccadic Target Jump Track */}
        <div className="bg-cyan-50/70 border border-cyan-200 rounded-xl p-2.5 mb-2.5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-extrabold text-cyan-950">
              {gameActive
                ? `👀 Tap the glowing dot fast! (Round ${round}/6)`
                : "👀 15s Saccadic Visual Reflex Track (Click Start & tap the moving dot)"}
            </span>
            <button
              onClick={startSaccadeTest}
              className="flex items-center gap-1 text-[10px] px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold"
            >
              <Play className="h-3 w-3" />
              {gameActive ? "Restart" : "Start Saccade Test"}
            </button>
          </div>
          <div className="grid grid-cols-5 gap-2">
            {[0, 1, 2, 3, 4].map((slot) => {
              const isTarget = gameActive && activeSlot === slot;
              return (
                <button
                  key={slot}
                  onClick={() => handleTargetHit(slot)}
                  className={`h-11 rounded-xl border-2 flex items-center justify-center transition ${
                    isTarget
                      ? "bg-emerald-500 border-emerald-700 text-white scale-105 shadow-md animate-pulse"
                      : "bg-white border-cyan-200 text-slate-300"
                  }`}
                >
                  <span className={`h-4 w-4 rounded-full ${isTarget ? "bg-white" : "bg-cyan-100"}`} />
                </button>
              );
            })}
          </div>
        </div>

        {/* Local Webcam Blink Mirror + Simulation Controls */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 mb-2.5">
          <div className="bg-slate-50 border border-slate-200 rounded-xl p-2 flex flex-col justify-between">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[10px] font-bold text-slate-700">Local-Only Blink Mirror</span>
              <button
                onClick={toggleWebcamPrivacyPreview}
                className={`flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-lg font-bold ${
                  camActive ? "bg-rose-500 text-white" : "bg-slate-200 hover:bg-slate-300 text-slate-800"
                }`}
              >
                {camActive ? <CameraOff className="h-3 w-3" /> : <Camera className="h-3 w-3" />}
                {camActive ? "Stop Cam" : "Enable Cam"}
              </button>
            </div>
            {camActive ? (
              <div className="flex items-center gap-2">
                <video ref={videoRef} autoPlay muted playsInline className="w-20 h-14 rounded-lg object-cover bg-slate-900" />
                <button
                  onClick={() => setBlinkCount((c) => c + 1)}
                  className="flex-1 py-2 px-2 rounded-lg bg-cyan-600 text-white text-[10px] font-bold"
                >
                  Log Blink ({blinkCount})
                </button>
              </div>
            ) : (
              <div className="text-[10px] text-slate-500 py-2">
                Zero video leaves your device. Optional webcam or slider calibration:
                <div className="mt-1 flex items-center justify-between">
                  <span>Blink Rate: <b>{oculoInput.blink_rate_per_min}/min</b></span>
                  <input
                    type="range"
                    min={4}
                    max={26}
                    step={0.5}
                    value={oculoInput.blink_rate_per_min}
                    onChange={(e) => setOculoInput({ ...oculoInput, blink_rate_per_min: Number(e.target.value) })}
                    className="w-24 accent-cyan-600"
                  />
                </div>
              </div>
            )}
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-xl p-2 flex flex-col justify-between gap-1.5">
            <div className="grid grid-cols-2 gap-1.5">
              <div className="bg-white rounded-lg p-1.5 border border-slate-200">
                <div className="text-[9px] text-slate-500">Saccade Latency</div>
                <div className="text-xs font-extrabold text-slate-900">{Math.round(oculoInput.saccade_latency_ms)} ms</div>
              </div>
              <div className="bg-white rounded-lg p-1.5 border border-slate-200">
                <div className="text-[9px] text-slate-500">Blink Cadence</div>
                <div className="text-xs font-extrabold text-slate-900">{oculoInput.blink_rate_per_min}/min</div>
              </div>
            </div>
            <div className="flex flex-wrap gap-1">
              <button
                onClick={() => onAnalyze(oculoInput, "parkinsons")}
                className="text-[10px] px-2 py-1 rounded-lg bg-sky-50 hover:bg-sky-100 text-sky-800 border border-sky-200 font-bold"
              >
                🧪 Sim PD Low Blink
              </button>
              <button
                onClick={() => onAnalyze(oculoInput, "ms")}
                className="text-[10px] px-2 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-800 border border-indigo-200 font-bold"
              >
                🧪 Sim MS Slow Saccade
              </button>
            </div>
          </div>
        </div>
      </div>

      {oculomotorResult && (
        <div className="text-xs text-slate-700 bg-cyan-50/80 border border-cyan-200 rounded-xl p-2.5">
          <span className="font-bold text-cyan-900">👁️ Oculomotor Insight: </span>
          {oculomotorResult.interpretation}
        </div>
      )}
    </section>
  );
}
