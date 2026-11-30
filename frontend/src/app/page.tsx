"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Award,
  Brain,
  CalendarCheck,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Fingerprint,
  HeartHandshake,
  Layers,
  MessageSquareHeart,
  Mic,
  RefreshCw,
  Smile,
  Sparkles,
  Sun,
  TrendingUp,
  Upload,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";
const MEDCARE_AGENT_URL = "https://medcare-chatbot-five.vercel.app";

interface SpiralPt {
  x: number;
  y: number;
  t: number;
}

function encodeMonoWav16k(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export default function NeuroEarlyWorkstation() {
  const [activeTab, setActiveTab] = useState<"screen" | "fusion" | "longitudinal" | "metrics" | "booking">("screen");
  const [engineHealth, setEngineHealth] = useState<any>(null);
  const [loadingMsg, setLoadingMsg] = useState<string | null>(null);
  const [includeMriInPreset, setIncludeMriInPreset] = useState<boolean>(true);
  const [activeCohortProfile, setActiveCohortProfile] = useState<string>("healthy");
  const [companionQuestion, setCompanionQuestion] = useState<"summary" | "habits" | "next">("summary");
  const [copiedSummary, setCopiedSummary] = useState<boolean>(false);

  const [patientId, setPatientId] = useState("PT-WELLNESS-01");
  const [patientName, setPatientName] = useState("David Miller (Proactive Brain Wellness)");
  const [patientAge, setPatientAge] = useState(58);
  const [patientSex, setPatientSex] = useState("Male");

  const [voiceResult, setVoiceResult] = useState<any>(null);
  const [motorResult, setMotorResult] = useState<any>(null);
  const [cognitiveResult, setCognitiveResult] = useState<any>(null);
  const [mriResult, setMriResult] = useState<any>(null);
  const [fusionResult, setFusionResult] = useState<any>(null);

  const [isRecordingMic, setIsRecordingMic] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [spiralPoints, setSpiralPoints] = useState<SpiralPt[]>([]);
  const [tapTimestamps, setTapTimestamps] = useState<number[]>([]);

  const [memoryTargetTiles, setMemoryTargetTiles] = useState<number[]>([1, 4, 7]);
  const [memoryFlashing, setMemoryFlashing] = useState<boolean>(false);
  const [memorySelected, setMemorySelected] = useState<number[]>([]);
  const [memoryFeedback, setMemoryFeedback] = useState<string>("Click 'Flash Pattern' to test memory!");

  const [cogInput, setCogInput] = useState({
    age: 58,
    sex: "Male",
    family_history_neuro: false,
    memory_accuracy_pct: 94,
    delayed_recall_pct: 92,
    trail_making_time_ms: 1180,
    trail_making_errors: 0,
    reaction_time_mean_ms: 310,
    reaction_time_std_ms: 32,
    rem_sleep_disorder: false,
    olfactory_loss_hyposmia: false,
    word_finding_difficulty: false,
    visual_or_motor_fatigue: false,
  });

  const trailSequence = ["1", "A", "2", "B", "3", "C"];
  const [trailStep, setTrailStep] = useState<number>(0);
  const [trailStartMs, setTrailStartMs] = useState<number | null>(null);
  const [showMriGradCam, setShowMriGradCam] = useState(true);

  const [patientsHistory, setPatientsHistory] = useState<any[]>([]);
  const [selectedHistoryPatientId, setSelectedHistoryPatientId] = useState<string>("PT-104");
  const [metricsData, setMetricsData] = useState<any>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`).then((r) => r.json()).then(setEngineHealth).catch(() => null);
    loadCohortPreset("healthy", true);
    fetchPatientsHistory();
    fetch(`${API_BASE}/api/metrics`).then((r) => r.json()).then(setMetricsData).catch(() => null);
  }, []);

  useEffect(() => {
    drawSpiralCanvas(spiralPoints);
  }, [spiralPoints]);

  const fetchPatientsHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/patients`);
      if (res.ok) setPatientsHistory(await res.json());
    } catch {}
  };

  const drawSpiralCanvas = (pts: SpiralPt[]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#f0fdf9";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    ctx.beginPath();
    ctx.strokeStyle = "#99f6e4";
    ctx.lineWidth = 3;
    ctx.setLineDash([5, 5]);
    for (let i = 0; i <= 240; i++) {
      const theta = 0.5 + (i / 240) * (5.3 * Math.PI);
      const r = 8.0 + 7.5 * theta;
      const x = cx + r * Math.cos(theta);
      const y = cy + r * Math.sin(theta);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (pts.length > 1) {
      ctx.beginPath();
      ctx.strokeStyle = "#0d9488";
      ctx.lineWidth = 3.5;
      ctx.lineCap = "round";
      pts.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.stroke();
    }
  };

  const loadCohortPreset = async (profile: string, withMri: boolean = includeMriInPreset) => {
    setLoadingMsg(`Simulating ${profile.toUpperCase()} Patient Data across all active tests...`);
    setActiveCohortProfile(profile);
    try {
      const res = await fetch(`${API_BASE}/api/assess/preset-full?profile=${profile}&include_mri=${withMri}`, { method: "POST" });
      const data = await res.json();
      setVoiceResult(data.voice_result);
      setMotorResult(data.motor_result);
      if (data.motor_input_points) setSpiralPoints(data.motor_input_points);
      if (data.cognitive_input) setCogInput(data.cognitive_input);
      setCognitiveResult(data.cognitive_result);
      setMriResult(data.mri_result);
      setFusionResult(data.fusion_result);
      if (data.fusion_result) {
        setPatientId(data.fusion_result.patient_id);
        setPatientName(data.fusion_result.patient_name);
      }
    } catch (e) {
      console.error(e);
    } finally {
      setLoadingMsg(null);
    }
  };

  const runGatedFusion = async (vRes = voiceResult, mRes = motorResult, cRes = cognitiveResult, iRes = mriResult, saveToDb = false) => {
    setLoadingMsg("Updating your personalized Brain Wellness & Multimodal Care Plan...");
    try {
      const res = await fetch(`${API_BASE}/api/fuse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          patient_id: patientId,
          patient_name: patientName,
          age: patientAge,
          sex: patientSex,
          visit_label: "Interactive Brain Wellness Checkup",
          save_to_history: saveToDb,
          voice_result: vRes,
          motor_result: mRes,
          cognitive_result: cRes,
          mri_result: iRes,
        }),
      });
      const data = await res.json();
      setFusionResult(data);
      if (saveToDb) await fetchPatientsHistory();
    } catch (e) {
      console.error(e);
    } finally {
      setLoadingMsg(null);
    }
  };

  const handleRecordLiveMic = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      setIsRecordingMic(true);
      const audioCtx = new AudioContext({ sampleRate: 16000 });
      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];
      processor.onaudioprocess = (e) => {
        chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(audioCtx.destination);

      setTimeout(async () => {
        processor.disconnect();
        source.disconnect();
        stream.getTracks().forEach((t) => t.stop());
        setIsRecordingMic(false);
        const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
        const merged = new Float32Array(totalLen);
        let offset = 0;
        for (const c of chunks) {
          merged.set(c, offset);
          offset += c.length;
        }
        const wavBlob = encodeMonoWav16k(merged, audioCtx.sampleRate);
        await audioCtx.close();

        const formData = new FormData();
        formData.append("file", wavBlob, "live_voice.wav");
        setLoadingMsg("Analyzing your vocal harmony, clarity (HNR) & speech rhythm...");
        const res = await fetch(`${API_BASE}/api/assess/voice`, { method: "POST", body: formData });
        const vData = await res.json();
        setVoiceResult(vData);
        await runGatedFusion(vData, motorResult, cognitiveResult, mriResult);
      }, 3800);
    } catch {
      handleVoiceUploadOrPreset(activeCohortProfile);
    }
  };

  const handleVoiceUploadOrPreset = async (preset?: string, file?: File) => {
    setLoadingMsg("Analyzing vocal stability, harmonics & speech flow...");
    const formData = new FormData();
    if (file) formData.append("file", file);
    if (preset) formData.append("preset_profile", preset);
    const res = await fetch(`${API_BASE}/api/assess/voice`, { method: "POST", body: formData });
    const vData = await res.json();
    setVoiceResult(vData);
    await runGatedFusion(vData, motorResult, cognitiveResult, mriResult);
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setIsDrawing(true);
    setSpiralPoints([{ x: ((e.clientX - rect.left) / rect.width) * 360, y: ((e.clientY - rect.top) / rect.height) * 360, t: performance.now() }]);
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawing) return;
    const rect = e.currentTarget.getBoundingClientRect();
    setSpiralPoints((prev) => [...prev, { x: ((e.clientX - rect.left) / rect.width) * 360, y: ((e.clientY - rect.top) / rect.height) * 360, t: performance.now() }]);
  };

  const handleCanvasPointerUp = () => setIsDrawing(false);

  const handleAnalyzeLiveMotor = async (preset?: string) => {
    setLoadingMsg("Calculating hand-coordination smoothness & rhythm stability...");
    const res = await fetch(`${API_BASE}/api/assess/motor`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spiral_points: preset ? [] : spiralPoints, tap_timestamps_ms: tapTimestamps, canvas_width: 360, canvas_height: 360, preset_profile: preset || null }),
    });
    const mData = await res.json();
    setMotorResult(mData);
    await runGatedFusion(voiceResult, mData, cognitiveResult, mriResult);
  };

  const startMemoryFlashGame = () => {
    const shuffled = [0, 1, 2, 3, 4, 5, 6, 7, 8].sort(() => 0.5 - Math.random()).slice(0, 3);
    setMemoryTargetTiles(shuffled);
    setMemorySelected([]);
    setMemoryFlashing(true);
    setMemoryFeedback("Memorize the 3 glowing green tiles!");
    setTimeout(() => {
      setMemoryFlashing(false);
      setMemoryFeedback("Now click the 3 tiles you saw!");
    }, 1500);
  };

  const handleMemoryTileClick = (idx: number) => {
    if (memoryFlashing || memorySelected.includes(idx)) return;
    const nextSel = [...memorySelected, idx];
    setMemorySelected(nextSel);
    if (nextSel.length === 3) {
      const hits = nextSel.filter((t) => memoryTargetTiles.includes(t)).length;
      const newRecallScore = hits === 3 ? 96 : hits === 2 ? 78 : 55;
      setCogInput((p) => ({ ...p, delayed_recall_pct: newRecallScore, memory_accuracy_pct: Math.min(100, newRecallScore + 3) }));
      setMemoryFeedback(hits === 3 ? "🌟 Awesome! 3/3 Perfect Memory Recall (96%)!" : `✨ Nice try! You matched ${hits}/3 tiles (${newRecallScore}%).`);
    }
  };

  const handleAnalyzeCognitive = async () => {
    setLoadingMsg("Evaluating memory vitality, focus speed & wellness indicators...");
    const res = await fetch(`${API_BASE}/api/assess/cognitive`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cogInput),
    });
    const cData = await res.json();
    setCognitiveResult(cData);
    await runGatedFusion(voiceResult, motorResult, cData, mriResult);
  };

  const handleMriUploadOrPreset = async (preset?: string, file?: File) => {
    setLoadingMsg("Running Brain MRI Structural & Grad-CAM XAI Analysis...");
    const formData = new FormData();
    if (file) formData.append("file", file);
    if (preset) formData.append("preset_profile", preset);
    const res = await fetch(`${API_BASE}/api/assess/mri`, { method: "POST", body: formData });
    const iData = await res.json();
    setMriResult(iData);
    await runGatedFusion(voiceResult, motorResult, cognitiveResult, iData);
  };

  const handleTrailNodeClick = (label: string) => {
    const expected = trailSequence[trailStep];
    if (label !== expected) {
      setCogInput((p) => ({ ...p, trail_making_errors: p.trail_making_errors + 1 }));
      return;
    }
    if (trailStep === 0) {
      setTrailStartMs(performance.now());
      setTrailStep(1);
    } else if (trailStep === trailSequence.length - 1) {
      const elapsed = Math.round(performance.now() - (trailStartMs || performance.now()));
      setCogInput((p) => ({ ...p, trail_making_time_ms: Math.max(450, Math.min(elapsed, 9000)) }));
      setTrailStep(0);
      setTrailStartMs(null);
    } else {
      setTrailStep(trailStep + 1);
    }
  };

  const handleDownloadPdfReport = async () => {
    if (!fusionResult) return;
    const res = await fetch(`${API_BASE}/api/report/pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fusionResult),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `NeuroEarly_Brain_Wellness_Report_${fusionResult.patient_id}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopySummaryForMedcare = () => {
    if (!fusionResult) return;
    const summaryText = `Hello MedCare Doctor Agent! I just completed my NeuroEarly AI Multimodal Checkup. Finding: ${fusionResult.primary_finding} (${fusionResult.triage_tier}, Confidence: ${fusionResult.confidence_score}%). I would like to book a neurologist appointment.`;
    navigator.clipboard.writeText(summaryText);
    setCopiedSummary(true);
    setTimeout(() => setCopiedSummary(false), 3000);
  };

  const activePatientHistory = patientsHistory.find((p) => p.id === selectedHistoryPatientId) || patientsHistory[0];
  const isHealthyTop = fusionResult?.primary_finding?.includes("Neurotypical");

  return (
    <div className="min-h-screen flex flex-col text-slate-800">
      <header className="border-b border-emerald-200/80 bg-white/95 backdrop-blur-md sticky top-0 z-30 shadow-xs">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-11 w-11 rounded-2xl bg-gradient-to-br from-emerald-500 via-teal-500 to-sky-500 flex items-center justify-center shadow-md shadow-emerald-500/20">
              <Brain className="h-6 w-6 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-extrabold tracking-tight text-slate-900">NeuroEarly AI</h1>
                <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-300 flex items-center gap-1">
                  <Sun className="h-3 w-3 text-amber-500" />
                  Patient Brain Wellness & Doctor Booking Suite
                </span>
              </div>
              <p className="text-xs text-slate-500">
                3-Minute Self-Screening • Simulated Patient Testing • Instant MedCare Doctor Appointment Booking
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 bg-emerald-50/70 px-3 py-1.5 rounded-2xl border border-emerald-200">
            <span className="text-xs text-emerald-900 mr-1 font-extrabold">🧪 Test Simulated Patient Data:</span>
            {[
              { id: "healthy", label: "🌿 Healthy Patient", activeCls: "bg-emerald-600 text-white border-emerald-600 shadow-xs" },
              { id: "alzheimers_mci", label: "🧩 Early Alzheimer's / MCI", activeCls: "bg-amber-500 text-white border-amber-500 shadow-xs" },
              { id: "parkinsons", label: "🎯 Early Parkinson's", activeCls: "bg-sky-600 text-white border-sky-600 shadow-xs" },
              { id: "ms", label: "⚡ Multiple Sclerosis", activeCls: "bg-indigo-600 text-white border-indigo-600 shadow-xs" },
            ].map((c) => (
              <button
                key={c.id}
                onClick={() => loadCohortPreset(c.id, includeMriInPreset)}
                className={`text-xs px-3 py-1.5 rounded-xl border font-bold transition hover:scale-[1.02] ${
                  activeCohortProfile === c.id ? c.activeCls : "border-slate-200 bg-white hover:bg-emerald-50 text-slate-700"
                }`}
              >
                {c.label}
              </button>
            ))}

            <label className="flex items-center gap-1.5 text-xs font-bold text-teal-900 bg-white px-2.5 py-1.5 rounded-xl border border-teal-200 cursor-pointer ml-1">
              <input
                type="checkbox"
                checked={includeMriInPreset}
                onChange={(e) => {
                  setIncludeMriInPreset(e.target.checked);
                  if (!e.target.checked) {
                    setMriResult(null);
                    runGatedFusion(voiceResult, motorResult, cognitiveResult, null);
                  } else {
                    loadCohortPreset(activeCohortProfile, true);
                  }
                }}
                className="accent-emerald-600"
              />
              + MRI Scan
            </label>
          </div>
        </div>

        <div className="max-w-7xl mx-auto px-4 flex flex-wrap items-center justify-between border-t border-slate-100 pt-1.5">
          <nav className="flex flex-wrap gap-1">
            {[
              { id: "screen", label: "1. Patient Self-Checkup (4 Activities)", icon: Smile },
              { id: "fusion", label: "2. AI Care Companion & XAI Result", icon: HeartHandshake },
              { id: "longitudinal", label: "3. Patient Progress History", icon: TrendingUp },
              { id: "metrics", label: "4. ML Accuracy & Validation Audit", icon: Award },
              { id: "booking", label: "5. Book Doctor Appointment (MedCare Agent)", icon: CalendarCheck },
            ].map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id as any)}
                  className={`flex items-center gap-2 px-3.5 py-2 text-xs font-bold rounded-t-xl border-b-2 transition ${
                    active ? "border-emerald-600 text-emerald-800 bg-emerald-50/90" : "border-transparent text-slate-500 hover:text-slate-800 hover:bg-slate-50"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {t.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 py-1.5 text-xs font-semibold text-emerald-700">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 animate-ping" />
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 -ml-3.5" />
            {engineHealth ? "AI Companion Ready" : "Connecting..."}
          </div>
        </div>
      </header>

      {fusionResult && (
        <div className={`border-b transition-colors ${isHealthyTop ? "bg-gradient-to-r from-emerald-500/10 via-teal-500/10 to-sky-500/10 border-emerald-200" : "bg-gradient-to-r from-amber-500/10 via-sky-500/10 to-indigo-500/10 border-sky-200"}`}>
          <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start sm:items-center gap-3.5">
              <div className={`p-2.5 rounded-2xl shadow-sm ${isHealthyTop ? "bg-emerald-500 text-white" : "bg-gradient-to-br from-teal-500 to-sky-600 text-white"}`}>
                <HeartHandshake className="h-6 w-6" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-extrabold uppercase tracking-wide px-2.5 py-0.5 rounded-full bg-white text-teal-800 border border-teal-200">
                    {isHealthyTop ? "🌟 Optimal Vitality" : "💡 Proactive Care Insight"}
                  </span>
                  <h2 className="text-sm sm:text-base font-extrabold text-slate-900">{fusionResult.primary_finding}</h2>
                  <span className="text-xs font-semibold text-teal-700 bg-teal-100/80 px-2 py-0.5 rounded-lg">
                    {fusionResult.modalities_used.length}/4 Activities • Confidence: {fusionResult.confidence_score}%
                  </span>
                </div>
                <p className="text-xs text-slate-600 mt-0.5">
                  <b className="text-teal-800">Recommended Care Step:</b> {fusionResult.clinical_action}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setActiveTab("booking")}
                className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-bold shadow-xs transition"
              >
                <CalendarCheck className="h-3.5 w-3.5" />
                Book Doctor Appointment →
              </button>
              <button
                onClick={handleDownloadPdfReport}
                className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold shadow-sm transition"
              >
                <Download className="h-3.5 w-3.5" />
                Download PDF Report
              </button>
            </div>
          </div>
        </div>
      )}

      {loadingMsg && (
        <div className="bg-emerald-600 text-white text-xs py-1.5 px-4 text-center font-semibold flex items-center justify-center gap-2">
          <RefreshCw className="h-3.5 w-3.5 animate-spin" />
          {loadingMsg}
        </div>
      )}

      <main className="max-w-7xl mx-auto w-full px-4 py-5 flex-1">
        <div className="space-y-5">
          {activeTab === "screen" && (
            <div className="bg-white/95 border border-emerald-200 rounded-2xl p-3.5 shadow-2xs flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-emerald-600" />
                <span className="text-xs font-extrabold text-slate-800">How a Patient Uses NeuroEarly AI:</span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { label: "1. Voice (4s)", done: !!voiceResult },
                  { label: "2. Spiral & Tap", done: !!motorResult },
                  { label: "3. Memory Game", done: !!cognitiveResult },
                  { label: "4. MRI (Optional)", done: !!mriResult },
                ].map((s, idx) => (
                  <span key={idx} className={`flex items-center gap-1 text-[11px] px-2.5 py-1 rounded-full font-bold border ${s.done ? "bg-emerald-100 text-emerald-800 border-emerald-300" : "bg-slate-100 text-slate-500 border-slate-200"}`}>
                    <CheckCircle2 className="h-3 w-3" />
                    {s.label}
                  </span>
                ))}
                <button onClick={() => setActiveTab("booking")} className="flex items-center gap-1 text-[11px] px-3 py-1 rounded-full font-bold bg-teal-600 hover:bg-teal-500 text-white transition">
                  <CalendarCheck className="h-3 w-3" />
                  5. Book Doctor Appointment →
                </button>
              </div>
            </div>
          )}

          {activeTab === "screen" && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {/* STEP 1: VOICE */}
              <section className="rounded-2xl border border-emerald-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="flex items-center gap-2">
                      <div className="p-2 rounded-xl bg-emerald-100 text-emerald-700"><Mic className="h-5 w-5" /></div>
                      <div>
                        <span className="text-[10px] font-extrabold uppercase tracking-wider text-emerald-700">Patient Step 1 • Voice Test</span>
                        <h2 className="text-sm font-extrabold text-slate-900">Voice & Speech Harmony Check</h2>
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 mb-3 bg-emerald-50/70 p-2 rounded-xl border border-emerald-200/70">
                    <button onClick={handleRecordLiveMic} disabled={isRecordingMic} className={`flex items-center gap-1 text-xs px-3 py-1.5 rounded-xl font-bold shadow-2xs transition ${isRecordingMic ? "bg-rose-500 text-white animate-pulse" : "bg-emerald-600 hover:bg-emerald-500 text-white"}`}>
                      <Mic className="h-3.5 w-3.5" />
                      {isRecordingMic ? "Recording (Say 'Ahhh')..." : "Record My Voice (4s)"}
                    </button>
                    <label className="flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-xl bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 font-semibold cursor-pointer">
                      <Upload className="h-3.5 w-3.5 text-teal-600" />
                      Upload .WAV
                      <input type="file" accept=".wav,audio/wav" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) handleVoiceUploadOrPreset(undefined, f); }} />
                    </label>
                    <button onClick={() => handleVoiceUploadOrPreset("parkinsons")} className="text-[11px] px-2 py-1 rounded-lg bg-white hover:bg-sky-50 text-sky-700 border border-sky-200 font-bold">🧪 Simulate PD Voice</button>
                    <button onClick={() => handleVoiceUploadOrPreset("alzheimers_mci")} className="text-[11px] px-2 py-1 rounded-lg bg-white hover:bg-amber-50 text-amber-700 border border-amber-200 font-bold">🧪 Simulate MCI Voice</button>
                  </div>

                  {voiceResult && (
                    <>
                      <div className="rounded-xl overflow-hidden border border-slate-200 mb-2.5 bg-slate-900">
                        <img src={voiceResult.visual_xai_base64} alt="Voice Acoustic XAI" className="w-full h-32 object-cover" />
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 mb-2.5">
                        {[
                          { label: "Vocal Jitter", val: `${voiceResult.biomarkers.jitter_local_pct}%`, norm: "< 1.04%" },
                          { label: "Clarity (HNR)", val: `${voiceResult.biomarkers.hnr_db} dB`, norm: "> 20 dB" },
                          { label: "Speech Pause", val: `${voiceResult.biomarkers.speech_pause_ratio_pct}%`, norm: "< 20%" },
                        ].map((m, i) => (
                          <div key={i} className="bg-slate-50 border border-slate-200/80 rounded-xl p-2">
                            <div className="text-[10px] font-semibold text-slate-500">{m.label}</div>
                            <div className="text-xs font-extrabold text-slate-900">{m.val}</div>
                            <div className="text-[10px] text-emerald-700 font-medium">Goal: {m.norm}</div>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </div>
                {voiceResult && <div className="text-xs text-slate-700 bg-emerald-50/80 border border-emerald-200 rounded-xl p-2.5"><span className="font-bold text-emerald-800">🎙️ Result: </span>{voiceResult.interpretation}</div>}
              </section>

              {/* STEP 2: MOTOR */}
              <section className="rounded-2xl border border-teal-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="flex items-center gap-2">
                      <div className="p-2 rounded-xl bg-teal-100 text-teal-700"><Fingerprint className="h-5 w-5" /></div>
                      <div>
                        <span className="text-[10px] font-extrabold uppercase tracking-wider text-teal-700">Patient Step 2 • Hand Coordination</span>
                        <h2 className="text-sm font-extrabold text-slate-900">Draw Spiral & Rapid Finger Tap</h2>
                      </div>
                    </div>
                    <div className="flex gap-1">
                      <button onClick={() => { setSpiralPoints([]); setTapTimestamps([]); }} className="text-[11px] px-2 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold">Clear</button>
                      <button onClick={() => handleAnalyzeLiveMotor()} className="text-[11px] px-2.5 py-1 rounded-lg bg-teal-600 hover:bg-teal-500 text-white font-bold">Analyze Drawing</button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                    <div className="flex flex-col items-center bg-teal-50/50 border border-teal-200 rounded-xl p-2">
                      <div className="text-[10px] font-bold text-teal-800 mb-1">Draw spiral here ({spiralPoints.length} pts)</div>
                      <canvas ref={canvasRef} width={360} height={360} onPointerDown={handleCanvasPointerDown} onPointerMove={handleCanvasPointerMove} onPointerUp={handleCanvasPointerUp} className="w-36 h-36 rounded-xl border border-teal-300 cursor-crosshair touch-none" />
                    </div>
                    <div className="flex flex-col justify-between bg-slate-50 border border-slate-200 rounded-xl p-2">
                      {motorResult?.visual_xai_base64 && (
                        <div className="flex flex-col items-center">
                          <div className="text-[10px] font-bold text-slate-600 mb-1">AI Tremor Saliency Map</div>
                          <img src={motorResult.visual_xai_base64} alt="Spiral Kinematic Heatmap" className="w-28 h-28 rounded-lg border border-slate-300 object-contain" />
                        </div>
                      )}
                      <div className="mt-1.5 flex items-center justify-between bg-white p-2 rounded-xl border border-teal-200">
                        <div>
                          <div className="text-[11px] font-extrabold text-slate-900">Tap Test ({tapTimestamps.length})</div>
                          <div className="text-[9px] text-slate-500">Tap 15+ times fast!</div>
                        </div>
                        <button onClick={() => setTapTimestamps((prev) => [...prev, performance.now()])} className="px-2.5 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-500 active:scale-95 text-white text-[11px] font-extrabold transition">TAP!</button>
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-1.5 mb-2.5">
                    <button onClick={() => handleAnalyzeLiveMotor("parkinsons")} className="text-[11px] px-2.5 py-1 rounded-lg bg-sky-50 hover:bg-sky-100 text-sky-800 border border-sky-200 font-bold">🧪 Simulate Parkinson&apos;s Shaky Spiral</button>
                    <button onClick={() => handleAnalyzeLiveMotor("healthy")} className="text-[11px] px-2.5 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 font-bold">🧪 Simulate Smooth Spiral</button>
                  </div>
                </div>
                {motorResult && <div className="text-xs text-slate-700 bg-teal-50/80 border border-teal-200 rounded-xl p-2.5"><span className="font-bold text-teal-800">✍️ Result: </span>{motorResult.interpretation}</div>}
              </section>

              {/* STEP 3: MEMORY */}
              <section className="rounded-2xl border border-sky-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="flex items-center gap-2">
                      <div className="p-2 rounded-xl bg-sky-100 text-sky-700"><Clock className="h-5 w-5" /></div>
                      <div>
                        <span className="text-[10px] font-extrabold uppercase tracking-wider text-sky-700">Patient Step 3 • Memory & Focus Game</span>
                        <h2 className="text-sm font-extrabold text-slate-900">3x3 Memory Grid & Speed Trail</h2>
                      </div>
                    </div>
                    <button onClick={handleAnalyzeCognitive} className="text-[11px] px-3 py-1.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-bold">Save Game Score</button>
                  </div>

                  <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                    <div className="bg-sky-50/60 border border-sky-200 rounded-xl p-2.5 flex flex-col justify-between">
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-[11px] font-extrabold text-slate-800">🧩 Memory Grid</span>
                        <button onClick={startMemoryFlashGame} className="text-[10px] px-2 py-0.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold">Flash Tiles</button>
                      </div>
                      <div className="grid grid-cols-3 gap-1 my-1 max-w-[118px] mx-auto">
                        {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((tile) => {
                          const isTarget = memoryTargetTiles.includes(tile);
                          const isPicked = memorySelected.includes(tile);
                          const showGreen = (memoryFlashing && isTarget) || (isPicked && isTarget);
                          const showAmber = isPicked && !isTarget;
                          return (
                            <button key={tile} onClick={() => handleMemoryTileClick(tile)} className={`h-8 w-8 rounded-lg border font-bold text-xs transition ${showGreen ? "bg-emerald-500 border-emerald-600 text-white scale-105" : showAmber ? "bg-amber-400 border-amber-500 text-white" : "bg-white hover:bg-sky-100 border-sky-200 text-slate-400"}`}>
                              {showGreen ? "★" : ""}
                            </button>
                          );
                        })}
                      </div>
                      <div className="text-[10px] text-center font-semibold text-sky-900">{memoryFeedback}</div>
                    </div>

                    <div className="bg-indigo-50/50 border border-indigo-200 rounded-xl p-2.5 flex flex-col justify-between">
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-[11px] font-extrabold text-slate-800">⚡ Click 1→A→2→B→3→C</span>
                        <span className="text-[10px] font-bold text-indigo-700">{cogInput.trail_making_time_ms}ms</span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 place-items-center my-1">
                        {["1", "A", "2", "B", "3", "C"].map((node, idx) => {
                          const done = idx < trailStep;
                          const isNext = idx === trailStep;
                          return (
                            <button key={node} onClick={() => handleTrailNodeClick(node)} className={`h-8 w-8 rounded-full text-xs font-extrabold border transition ${done ? "bg-emerald-500 border-emerald-600 text-white" : isNext ? "bg-sky-600 border-sky-700 text-white ring-2 ring-sky-300 animate-pulse" : "bg-white border-indigo-200 text-slate-700"}`}>
                              {node}
                            </button>
                          );
                        })}
                      </div>
                      <div className="text-[10px] text-center text-indigo-800 font-semibold">Memory Score: <b>{cogInput.delayed_recall_pct}%</b></div>
                    </div>
                  </div>
                </div>
                {cognitiveResult && <div className="text-xs text-slate-700 bg-sky-50/80 border border-sky-200 rounded-xl p-2.5"><span className="font-bold text-sky-800">🧩 Result: </span>{cognitiveResult.interpretation}</div>}
              </section>

              {/* STEP 4: MRI */}
              <section className="rounded-2xl border border-indigo-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="flex items-center gap-2">
                      <div className="p-2 rounded-xl bg-indigo-100 text-indigo-700"><Layers className="h-5 w-5" /></div>
                      <div>
                        <span className="text-[10px] font-extrabold uppercase tracking-wider text-indigo-700">Patient Step 4 • Optional Brain Scan</span>
                        <h2 className="text-sm font-extrabold text-slate-900">Brain MRI & Grad-CAM Heatmap</h2>
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <label className="flex items-center gap-1 text-[11px] px-2.5 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-bold cursor-pointer">
                        <Upload className="h-3 w-3" />
                        Upload MRI
                        <input type="file" accept="image/png,image/jpeg" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) handleMriUploadOrPreset(undefined, f); }} />
                      </label>
                      {mriResult && <button onClick={() => { setMriResult(null); runGatedFusion(voiceResult, motorResult, cognitiveResult, null); }} className="text-[11px] px-2 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold">Skip MRI</button>}
                    </div>
                  </div>

                  {mriResult ? (
                    <>
                      <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                        <div className="bg-slate-900 border border-slate-200 rounded-xl p-2 flex flex-col items-center">
                          <span className="text-[10px] text-slate-300 mb-1">Uploaded Brain MRI</span>
                          <img src={mriResult.raw_mri_base64} alt="Raw Brain MRI" className="w-32 h-32 rounded-lg object-contain" />
                        </div>
                        <div className="bg-slate-900 border border-indigo-300 rounded-xl p-2 flex flex-col items-center">
                          <span className="text-[10px] text-emerald-300 mb-1 font-bold">AI Grad-CAM Heatmap</span>
                          <img src={showMriGradCam ? mriResult.visual_xai_base64 : mriResult.raw_mri_base64} alt="Grad-CAM Brain MRI" className="w-32 h-32 rounded-lg object-contain" />
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-1.5 mb-2.5">
                        <button onClick={() => handleMriUploadOrPreset("alzheimers_mci")} className="text-[11px] px-2 py-1 rounded-lg bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 font-bold">🧪 Simulate Alzheimer&apos;s Atrophy MRI</button>
                        <button onClick={() => handleMriUploadOrPreset("ms")} className="text-[11px] px-2 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-800 border border-indigo-200 font-bold">🧪 Simulate MS Lesions MRI</button>
                      </div>
                    </>
                  ) : (
                    <div className="h-48 rounded-xl border-2 border-dashed border-emerald-300 bg-emerald-50/40 flex flex-col items-center justify-center p-4 text-center mb-2.5">
                      <Sun className="h-7 w-7 text-emerald-600 mb-1.5" />
                      <div className="text-xs font-extrabold text-slate-800 mb-1">At-Home Digital Mode (No MRI Required!)</div>
                      <button onClick={() => handleMriUploadOrPreset(activeCohortProfile)} className="text-xs px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-bold">+ Simulate Hospital Brain MRI ({activeCohortProfile.toUpperCase()})</button>
                    </div>
                  )}
                </div>
                {mriResult && <div className="text-xs text-slate-700 bg-indigo-50/80 border border-indigo-200 rounded-xl p-2.5"><span className="font-bold text-indigo-800">🧠 Result: </span>{mriResult.interpretation}</div>}
              </section>
            </div>
          )}

          {/* TAB 2: XAI */}
          {activeTab === "fusion" && fusionResult && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
              <h3 className="text-sm font-extrabold text-slate-900">Multimodal Disease Risk Probabilities (with 95% Confidence Intervals)</h3>
              {[
                { key: "healthy", barColor: "bg-emerald-500" },
                { key: "alzheimers_mci", barColor: "bg-amber-500" },
                { key: "parkinsons", barColor: "bg-sky-500" },
                { key: "ms", barColor: "bg-indigo-500" },
              ].map((item) => {
                const prob = fusionResult.disease_risks[item.key] || 0;
                const ci = fusionResult.confidence_intervals[item.key] || { ci_lower: prob, ci_upper: prob };
                return (
                  <div key={item.key} className="bg-slate-50 border border-slate-200 rounded-xl p-3">
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="font-extrabold text-slate-900">{fusionResult.disease_labels[item.key]}</span>
                      <span className="font-extrabold text-slate-900">{prob.toFixed(1)}% (95% CI: {ci.ci_lower}%–{ci.ci_upper}%)</span>
                    </div>
                    <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
                      <div className={`h-full ${item.barColor} rounded-full`} style={{ width: `${Math.min(100, prob)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* TAB 3: LONGITUDINAL */}
          {activeTab === "longitudinal" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              <div className="rounded-2xl border border-slate-200 bg-white p-4 space-y-2 shadow-xs">
                {patientsHistory.map((p) => (
                  <button key={p.id} onClick={() => setSelectedHistoryPatientId(p.id)} className={`w-full text-left p-3 rounded-xl border transition ${selectedHistoryPatientId === p.id ? "bg-emerald-600 border-emerald-600 text-white" : "bg-slate-50 border-slate-200 text-slate-700"}`}>
                    <div className="text-xs font-extrabold">{p.full_name}</div>
                    <div className="text-[11px] opacity-80">{p.id} • {p.visits?.length || 0} Visits</div>
                  </button>
                ))}
              </div>
              <div className="lg:col-span-2 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
                {activePatientHistory?.visits?.map((v: any, idx: number) => (
                  <div key={idx} className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 mb-3">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs font-extrabold text-teal-800">{v.visit_label}</span>
                      <span className="text-xs font-bold text-slate-700">{v.primary_finding}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 4: METRICS */}
          {activeTab === "metrics" && metricsData && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <h2 className="text-base font-extrabold text-slate-900 mb-3">Trained Specialist ML Models — Accuracy & Generalization Audit</h2>
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 bg-slate-50">
                    <th className="py-2 px-3">Specialist Branch</th>
                    <th className="py-2 px-3">Train Acc</th>
                    <th className="py-2 px-3">Unseen Test Acc</th>
                    <th className="py-2 px-3">5-Fold CV</th>
                    <th className="py-2 px-3">ROC-AUC</th>
                    <th className="py-2 px-3">F1</th>
                  </tr>
                </thead>
                <tbody>
                  {metricsData.specialist_branches.map((b: any, i: number) => (
                    <tr key={i} className="border-b border-slate-100">
                      <td className="py-2.5 px-3 font-extrabold text-slate-900">{b.branch}</td>
                      <td className="py-2.5 px-3 font-mono font-bold">{b.train_accuracy_pct}%</td>
                      <td className="py-2.5 px-3 font-mono text-emerald-700 font-extrabold">{b.accuracy_pct}%</td>
                      <td className="py-2.5 px-3 font-mono text-teal-700 font-bold">{b.cv_5fold_mean_pct}% ±{b.cv_5fold_std_pct}%</td>
                      <td className="py-2.5 px-3 font-mono text-sky-700 font-extrabold">{b.roc_auc}</td>
                      <td className="py-2.5 px-3 font-mono font-bold">{b.f1_score}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* TAB 5: DEDICATED MEDCARE DOCTOR APPOINTMENT BOOKING AGENT PAGE */}
          {activeTab === "booking" && (
            <div className="rounded-2xl border-2 border-teal-300 bg-white shadow-md overflow-hidden flex flex-col">
              <div className="bg-gradient-to-r from-emerald-600 via-teal-600 to-sky-600 px-5 py-3.5 text-white flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <MessageSquareHeart className="h-6 w-6 text-white" />
                  <div>
                    <h2 className="text-sm sm:text-base font-extrabold">MedCare AI — Doctor Appointment Booking & Care Assistant</h2>
                    <p className="text-xs text-emerald-100">Copy your NeuroEarly AI screening summary below and chat with MedCare AI to book your specialist consultation</p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {fusionResult && (
                    <button onClick={handleCopySummaryForMedcare} className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-white text-teal-900 hover:bg-emerald-50 font-extrabold shadow-xs transition">
                      {copiedSummary ? <Check className="h-4 w-4 text-emerald-600" /> : <Copy className="h-4 w-4 text-teal-700" />}
                      {copiedSummary ? "Copied! Paste into Chat Below" : "Copy My Screening Summary for Chat"}
                    </button>
                  )}
                  <a href={MEDCARE_AGENT_URL} target="_blank" rel="noreferrer" className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-xl bg-white/20 hover:bg-white/30 text-white font-bold transition">
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open in New Tab
                  </a>
                </div>
              </div>
              <div className="w-full h-[720px] bg-slate-50">
                <iframe src={MEDCARE_AGENT_URL} title="MedCare AI Doctor Appointment Agent" className="w-full h-full border-0" allow="microphone; geolocation" />
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
