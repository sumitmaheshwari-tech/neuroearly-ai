"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Award,
  Brain,
  CalendarCheck,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Download,
  ExternalLink,
  Eye,
  FileText,
  Fingerprint,
  HeartHandshake,
  Layers,
  MessageSquareHeart,
  Mic,
  RefreshCw,
  Save,
  Smile,
  Sparkles,
  Sun,
  TrendingUp,
  Upload,
  UserCheck,
  X,
} from "lucide-react";

import CounterfactualSimulator from "@/components/CounterfactualSimulator";
import LongitudinalTrendChart from "@/components/LongitudinalTrendChart";
import OculomotorCard from "@/components/OculomotorCard";
import SpeechNlpCard from "@/components/SpeechNlpCard";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ??
  (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");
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

function fisherYatesPick(arr: number[], count: number): number[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, count);
}

export default function NeuroEarlyWorkstation() {
  const [activeTab, setActiveTab] = useState<"screen" | "fusion" | "longitudinal" | "metrics" | "booking">("screen");
  const [engineHealth, setEngineHealth] = useState<any>(null);
  const [loadingMsg, setLoadingMsg] = useState<string | null>(null);
  const [errorAlert, setErrorAlert] = useState<string | null>(null);
  const [saveToast, setSaveToast] = useState<string | null>(null);

  const [includeMriInPreset, setIncludeMriInPreset] = useState<boolean>(true);
  const [activeCohortProfile, setActiveCohortProfile] = useState<string>("healthy");
  const [companionQuestion, setCompanionQuestion] = useState<"summary" | "habits" | "next">("summary");
  const [copiedSummary, setCopiedSummary] = useState<boolean>(false);

  // Editable Patient Profile Intake State
  const [patientId, setPatientId] = useState("PT-WELLNESS-01");
  const [patientName, setPatientName] = useState("David Miller (Healthy Control)");
  const [patientAge, setPatientAge] = useState<number>(58);
  const [patientSex, setPatientSex] = useState<string>("Male");
  const [visitLabel, setVisitLabel] = useState<string>("Interactive Brain Wellness Checkup");

  // 6 Modality Branch States
  const [voiceResult, setVoiceResult] = useState<any>(null);
  const [motorResult, setMotorResult] = useState<any>(null);
  const [cognitiveResult, setCognitiveResult] = useState<any>(null);
  const [speechNlpResult, setSpeechNlpResult] = useState<any>(null);
  const [oculomotorResult, setOculomotorResult] = useState<any>(null);
  const [mriResult, setMriResult] = useState<any>(null);
  const [fusionResult, setFusionResult] = useState<any>(null);

  // Live Microphone Recording State (Countdown + VU Level Meter)
  const [isRecordingMic, setIsRecordingMic] = useState(false);
  const [recordCountdown, setRecordCountdown] = useState<number>(0);
  const [micLevelPct, setMicLevelPct] = useState<number>(0);

  // Interactive Spiral Canvas & Finger Tapping State
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [spiralPoints, setSpiralPoints] = useState<SpiralPt[]>([]);
  const [tapTimestamps, setTapTimestamps] = useState<number[]>([]);

  // Interactive 3x3 Memory Flash Mini-Game State
  const [memoryTargetTiles, setMemoryTargetTiles] = useState<number[]>([1, 4, 7]);
  const [memoryFlashing, setMemoryFlashing] = useState<boolean>(false);
  const [memorySelected, setMemorySelected] = useState<number[]>([]);
  const [memoryFeedback, setMemoryFeedback] = useState<string>("Click 'Flash Tiles' to test memory!");

  // Interactive Cognitive & Prodromal State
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

  // Innovation 1: Speech NLP Transcript State
  const [nlpTranscript, setNlpTranscript] = useState<string>("");

  // Innovation 2: Oculomotor Input State
  const [oculoInput, setOculoInput] = useState({
    blink_rate_per_min: 16.5,
    saccade_latency_ms: 205,
    smooth_pursuit_error_px: 10.5,
    facial_symmetry_pct: 95.5,
  });

  // Interactive Trail-Making Mini-Test (`1 -> A -> 2 -> B -> 3 -> C`)
  const trailSequence = ["1", "A", "2", "B", "3", "C"];
  const [trailStep, setTrailStep] = useState<number>(0);
  const [trailStartMs, setTrailStartMs] = useState<number | null>(null);

  // MRI View Mode (Wired Toggle!)
  const [showMriGradCam, setShowMriGradCam] = useState(true);

  // Longitudinal & Metrics Data
  const [patientsHistory, setPatientsHistory] = useState<any[]>([]);
  const [selectedHistoryPatientId, setSelectedHistoryPatientId] = useState<string>("PT-101");
  const [metricsData, setMetricsData] = useState<any>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setEngineHealth)
      .catch(() => setErrorAlert("Cannot reach NeuroEarly AI Backend API. Please check deployment status or local backend."));
    loadCohortPreset("healthy", true);
    fetchPatientsHistory();
    fetch(`${API_BASE}/api/metrics`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setMetricsData)
      .catch(() => null);
  }, []);

  useEffect(() => {
    drawSpiralCanvas(spiralPoints);
  }, [spiralPoints]);

  const parseError = async (res: Response) => {
    try {
      const err = await res.json();
      return err.detail || `Server error (${res.status})`;
    } catch {
      return `Request failed with status ${res.status}`;
    }
  };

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
    setErrorAlert(null);
    setLoadingMsg(`Simulating ${profile.toUpperCase()} Patient Data across all 6 modalities...`);
    setActiveCohortProfile(profile);
    try {
      const res = await fetch(
        `${API_BASE}/api/assess/preset-full?profile=${profile}&include_mri=${withMri}`,
        { method: "POST" }
      );
      if (!res.ok) throw new Error(await parseError(res));
      const data = await res.json();
      setVoiceResult(data.voice_result);
      setMotorResult(data.motor_result);
      if (data.motor_input_points) setSpiralPoints(data.motor_input_points);
      if (data.cognitive_input) setCogInput(data.cognitive_input);
      setCognitiveResult(data.cognitive_result);
      if (data.speech_nlp_input) setNlpTranscript(data.speech_nlp_input.transcript);
      setSpeechNlpResult(data.speech_nlp_result);
      if (data.oculomotor_input) setOculoInput(data.oculomotor_input);
      setOculomotorResult(data.oculomotor_result);
      setMriResult(data.mri_result);
      setFusionResult(data.fusion_result);
      if (data.patient_meta) {
        setPatientId(data.patient_meta.patient_id);
        setPatientName(data.patient_meta.patient_name);
        setPatientAge(data.patient_meta.age);
        setPatientSex(data.patient_meta.sex);
      }
    } catch (e: any) {
      setErrorAlert(e.message || "Failed to run simulated cohort preset.");
    } finally {
      setLoadingMsg(null);
    }
  };

  const runGatedFusion = async (
    overrides?: {
      voice?: any;
      motor?: any;
      cognitive?: any;
      speech_nlp?: any;
      oculomotor?: any;
      mri?: any;
    },
    saveToDb = false
  ) => {
    setErrorAlert(null);
    const vRes = overrides && "voice" in overrides ? overrides.voice : voiceResult;
    const mRes = overrides && "motor" in overrides ? overrides.motor : motorResult;
    const cRes = overrides && "cognitive" in overrides ? overrides.cognitive : cognitiveResult;
    const nRes = overrides && "speech_nlp" in overrides ? overrides.speech_nlp : speechNlpResult;
    const oRes = overrides && "oculomotor" in overrides ? overrides.oculomotor : oculomotorResult;
    const iRes = overrides && "mri" in overrides ? overrides.mri : mriResult;

    setLoadingMsg(saveToDb ? "Saving visit to SQLite Longitudinal Brain Twin..." : "Running Centered-LLR Gated Fusion...");
    try {
      const res = await fetch(`${API_BASE}/api/fuse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          patient_id: patientId.trim() || "PT-LIVE-01",
          patient_name: patientName.trim() || "Live Screening Patient",
          age: Number(patientAge) || 55,
          sex: patientSex,
          visit_label: visitLabel.trim() || "Interactive Brain Wellness Checkup",
          save_to_history: saveToDb,
          voice_result: vRes,
          motor_result: mRes,
          cognitive_result: cRes,
          speech_nlp_result: nRes,
          oculomotor_result: oRes,
          mri_result: iRes,
        }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const data = await res.json();
      setFusionResult(data);
      if (saveToDb) {
        await fetchPatientsHistory();
        setSelectedHistoryPatientId(data.patient_id);
        setSaveToast(`Saved "${data.visit_label}" for ${data.patient_name} to SQLite Longitudinal History!`);
        setTimeout(() => setSaveToast(null), 4500);
      }
    } catch (e: any) {
      setErrorAlert(e.message || "Multimodal fusion failed.");
    } finally {
      setLoadingMsg(null);
    }
  };

  // Live Microphone Recording with 4-Second Countdown & Real-Time Audio VU Meter
  const handleRecordLiveMic = async () => {
    setErrorAlert(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      setIsRecordingMic(true);
      setRecordCountdown(4);
      const audioCtx = new AudioContext({ sampleRate: 16000 });
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(audioCtx.destination);

      const dataArray = new Uint8Array(analyser.frequencyBinCount);
      const vuInterval = setInterval(() => {
        analyser.getByteTimeDomainData(dataArray);
        let maxAmp = 0;
        for (let i = 0; i < dataArray.length; i++) {
          maxAmp = Math.max(maxAmp, Math.abs(dataArray[i] - 128) / 128);
        }
        setMicLevelPct(Math.min(100, Math.round(maxAmp * 180)));
      }, 90);

      const cdInterval = setInterval(() => {
        setRecordCountdown((prev) => Math.max(0, prev - 1));
      }, 1000);

      processor.onaudioprocess = (e) => {
        chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };

      setTimeout(async () => {
        clearInterval(vuInterval);
        clearInterval(cdInterval);
        setMicLevelPct(0);
        setRecordCountdown(0);
        processor.disconnect();
        analyser.disconnect();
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
        setLoadingMsg("Analyzing live vocal harmony, clarity (HNR) & speech rhythm...");
        try {
          const res = await fetch(`${API_BASE}/api/assess/voice`, { method: "POST", body: formData });
          if (!res.ok) throw new Error(await parseError(res));
          const vData = await res.json();
          setVoiceResult(vData);
          await runGatedFusion({ voice: vData });
        } catch (err: any) {
          setErrorAlert(err.message || "Live audio quality check failed.");
          setLoadingMsg(null);
        }
      }, 4000);
    } catch {
      setIsRecordingMic(false);
      setErrorAlert(
        "Microphone access was blocked or unavailable. Please allow microphone permissions, upload a .wav file from demo_samples/, or click a Simulate button."
      );
    }
  };

  const handleVoiceUploadOrPreset = async (preset?: string, file?: File) => {
    setErrorAlert(null);
    setLoadingMsg("Analyzing vocal stability, harmonics & speech flow...");
    try {
      const formData = new FormData();
      if (file) formData.append("file", file);
      if (preset) formData.append("preset_profile", preset);
      const res = await fetch(`${API_BASE}/api/assess/voice`, { method: "POST", body: formData });
      if (!res.ok) throw new Error(await parseError(res));
      const vData = await res.json();
      setVoiceResult(vData);
      await runGatedFusion({ voice: vData });
    } catch (e: any) {
      setErrorAlert(e.message || "Voice analysis failed.");
      setLoadingMsg(null);
    }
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
    setErrorAlert(null);
    setLoadingMsg("Calculating hand-coordination smoothness & 4-6Hz tremor spectrum...");
    try {
      const res = await fetch(`${API_BASE}/api/assess/motor`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spiral_points: preset ? [] : spiralPoints,
          tap_timestamps_ms: tapTimestamps,
          canvas_width: 360,
          canvas_height: 360,
          preset_profile: preset || null,
        }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const mData = await res.json();
      setMotorResult(mData);
      // BUG FIX: Sync left drawing canvas to simulated spiral trajectory!
      if (preset && mData.spiral_points) {
        setSpiralPoints(mData.spiral_points);
      }
      await runGatedFusion({ motor: mData });
    } catch (e: any) {
      setErrorAlert(e.message || "Motor analysis failed.");
      setLoadingMsg(null);
    }
  };

  const startMemoryFlashGame = () => {
    // BUG FIX: Unbiased Fisher-Yates shuffle
    const chosen = fisherYatesPick([0, 1, 2, 3, 4, 5, 6, 7, 8], 3);
    setMemoryTargetTiles(chosen);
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
      setCogInput((p) => ({
        ...p,
        delayed_recall_pct: newRecallScore,
        memory_accuracy_pct: Math.min(100, newRecallScore + 3),
      }));
      setMemoryFeedback(
        hits === 3 ? "🌟 Awesome! 3/3 Perfect Recall (96%)!" : `✨ Matched ${hits}/3 tiles (${newRecallScore}%).`
      );
    }
  };

  const handleAnalyzeCognitive = async () => {
    setErrorAlert(null);
    setLoadingMsg("Evaluating memory vitality, executive speed & prodromal indicators...");
    try {
      const res = await fetch(`${API_BASE}/api/assess/cognitive`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...cogInput, age: Number(patientAge) || cogInput.age, sex: patientSex }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const cData = await res.json();
      setCognitiveResult(cData);
      await runGatedFusion({ cognitive: cData });
    } catch (e: any) {
      setErrorAlert(e.message || "Cognitive evaluation failed.");
      setLoadingMsg(null);
    }
  };

  const handleAnalyzeSpeechNlp = async (transcript: string, durationSec: number, preset?: string) => {
    setErrorAlert(null);
    setLoadingMsg("Analyzing Picture-Description lexical richness, idea density & disfluencies...");
    try {
      const res = await fetch(`${API_BASE}/api/assess/speech-nlp`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript, duration_sec: durationSec, preset_profile: preset || null }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const nData = await res.json();
      setSpeechNlpResult(nData);
      if (nData.transcript_analyzed) setNlpTranscript(nData.transcript_analyzed);
      await runGatedFusion({ speech_nlp: nData });
    } catch (e: any) {
      setErrorAlert(e.message || "Speech NLP evaluation failed.");
      setLoadingMsg(null);
    }
  };

  const handleAnalyzeOculomotor = async (payload: any, preset?: string) => {
    setErrorAlert(null);
    setLoadingMsg("Evaluating saccadic latency, smooth pursuit & spontaneous blink cadence...");
    try {
      const res = await fetch(`${API_BASE}/api/assess/oculomotor`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, preset_profile: preset || null }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const oData = await res.json();
      setOculomotorResult(oData);
      if (oData.input_metrics) setOculoInput(oData.input_metrics);
      await runGatedFusion({ oculomotor: oData });
    } catch (e: any) {
      setErrorAlert(e.message || "Oculomotor analysis failed.");
      setLoadingMsg(null);
    }
  };

  const handleMriUploadOrPreset = async (preset?: string, file?: File) => {
    setErrorAlert(null);
    setLoadingMsg("Running OOD MRI Safety Guardrail + Structural ROI Saliency...");
    try {
      const formData = new FormData();
      if (file) formData.append("file", file);
      if (preset) formData.append("preset_profile", preset);
      const res = await fetch(`${API_BASE}/api/assess/mri`, { method: "POST", body: formData });
      if (!res.ok) throw new Error(await parseError(res));
      const iData = await res.json();
      setMriResult(iData);
      await runGatedFusion({ mri: iData });
    } catch (e: any) {
      setErrorAlert(e.message || "Brain MRI analysis rejected or failed.");
      setLoadingMsg(null);
    }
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
    setErrorAlert(null);
    setLoadingMsg("Generating Visual Clinical PDF Report with embedded heatmaps...");
    try {
      const res = await fetch(`${API_BASE}/api/report/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fusion_result: fusionResult,
          voice_xai_base64: voiceResult?.visual_xai_base64 || null,
          motor_xai_base64: motorResult?.visual_xai_base64 || null,
          mri_xai_base64: mriResult?.visual_xai_base64 || null,
        }),
      });
      if (!res.ok) throw new Error(await parseError(res));
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `NeuroEarly_Visual_Report_${fusionResult.patient_id}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e: any) {
      setErrorAlert(e.message || "Failed to generate PDF report.");
    } finally {
      setLoadingMsg(null);
    }
  };

  const handleCopySummaryForMedcare = () => {
    if (!fusionResult) return;
    const summaryText = `Hello MedCare Doctor Agent! Patient: ${patientName} (${patientAge}y ${patientSex}). I completed my NeuroEarly AI 6-Modality Checkup (${fusionResult.modalities_used.join(", ").toUpperCase()}). Primary Finding: ${fusionResult.primary_finding} | Triage: ${fusionResult.triage_tier} | Confidence: ${fusionResult.confidence_score}%. I would like to book a specialist consultation.`;
    navigator.clipboard.writeText(summaryText);
    setCopiedSummary(true);
    setTimeout(() => setCopiedSummary(false), 3000);
  };

  const handleCounterfactualToggle = (included: Record<string, boolean>) => {
    runGatedFusion({
      voice: included.voice ? voiceResult : null,
      motor: included.motor ? motorResult : null,
      cognitive: included.cognitive ? cognitiveResult : null,
      speech_nlp: included.speech_nlp ? speechNlpResult : null,
      oculomotor: included.oculomotor ? oculomotorResult : null,
      mri: included.mri ? mriResult : null,
    });
  };

  const activePatientHistory =
    patientsHistory.find((p) => p.id === selectedHistoryPatientId) || patientsHistory[0];
  const isHealthyTop = fusionResult?.primary_finding?.includes("Neurotypical");

  return (
    <div className="min-h-screen flex flex-col text-slate-800">
      {/* Bright, Uplifting Header Bar */}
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
                  v2.0 • 6-Modality Brain Wellness & Doctor Booking Suite
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Centered-LLR Gated Fusion • OOD Clinical Safety Guardrails • Speech NLP + Eye-Tracking + MedCare Booking
              </p>
            </div>
          </div>

          {/* 1-Click Simulated Patient Data Controls */}
          <div className="flex flex-wrap items-center gap-1.5 bg-emerald-50/70 px-3 py-1.5 rounded-2xl border border-emerald-200">
            <span className="text-xs text-emerald-900 mr-1 font-extrabold">🧪 Test Simulated Patient:</span>
            {[
              { id: "healthy", label: "🌿 Healthy", activeCls: "bg-emerald-600 text-white border-emerald-600" },
              { id: "alzheimers_mci", label: "🧩 Early MCI/AD", activeCls: "bg-amber-500 text-white border-amber-500" },
              { id: "parkinsons", label: "🎯 Early PD", activeCls: "bg-sky-600 text-white border-sky-600" },
              { id: "ms", label: "⚡ Early MS", activeCls: "bg-indigo-600 text-white border-indigo-600" },
            ].map((c) => (
              <button
                key={c.id}
                onClick={() => loadCohortPreset(c.id, includeMriInPreset)}
                className={`text-xs px-2.5 py-1.5 rounded-xl border font-bold transition hover:scale-[1.02] ${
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
                    runGatedFusion({ mri: null });
                  } else {
                    loadCohortPreset(activeCohortProfile, true);
                  }
                }}
                className="accent-emerald-600"
              />
              + MRI
            </label>
          </div>
        </div>

        {/* Clean 5-Tab Navigation Bar */}
        <div className="max-w-7xl mx-auto px-4 flex flex-wrap items-center justify-between border-t border-slate-100 pt-1.5">
          <nav className="flex flex-wrap gap-1">
            {[
              { id: "screen", label: "1. Patient Self-Checkup (6 Modalities)", icon: Smile },
              { id: "fusion", label: "2. AI Care Companion & What-If XAI", icon: HeartHandshake },
              { id: "longitudinal", label: "3. Longitudinal Progress Charts", icon: TrendingUp },
              { id: "metrics", label: "4. ML Confusion Matrix & Ablation Audit", icon: Award },
              { id: "booking", label: "5. Book Doctor Appointment (MedCare)", icon: CalendarCheck },
            ].map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id as any)}
                  className={`flex items-center gap-2 px-3.5 py-2 text-xs font-bold rounded-t-xl border-b-2 transition ${
                    active
                      ? "border-emerald-600 text-emerald-800 bg-emerald-50/90"
                      : "border-transparent text-slate-500 hover:text-slate-800 hover:bg-slate-50"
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
            {engineHealth ? `v2.0 Online (${engineHealth.loaded_model_artifacts?.length || 6} Models Cached)` : "Connecting..."}
          </div>
        </div>
      </header>

      {/* Positive Energy Hero Result Banner + Restored Save Visit Button */}
      {fusionResult && (
        <div
          className={`border-b transition-colors ${
            isHealthyTop
              ? "bg-gradient-to-r from-emerald-500/10 via-teal-500/10 to-sky-500/10 border-emerald-200"
              : "bg-gradient-to-r from-amber-500/10 via-sky-500/10 to-indigo-500/10 border-sky-200"
          }`}
        >
          <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start sm:items-center gap-3">
              <div
                className={`p-2.5 rounded-2xl shadow-sm ${
                  isHealthyTop ? "bg-emerald-500 text-white" : "bg-gradient-to-br from-teal-500 to-sky-600 text-white"
                }`}
              >
                <HeartHandshake className="h-6 w-6" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-extrabold uppercase tracking-wide px-2.5 py-0.5 rounded-full bg-white text-teal-800 border border-teal-200">
                    {isHealthyTop ? "🌟 Optimal Vitality" : "💡 Proactive Care Insight"}
                  </span>
                  <h2 className="text-sm sm:text-base font-extrabold text-slate-900">
                    {fusionResult.primary_finding}
                  </h2>
                  <span className="text-xs font-semibold text-teal-700 bg-teal-100/80 px-2 py-0.5 rounded-lg">
                    {fusionResult.modalities_used.length}/6 Modalities • Confidence: {fusionResult.confidence_score}% (±{fusionResult.uncertainty_pct}%)
                  </span>
                </div>
                <p className="text-xs text-slate-600 mt-0.5">
                  <b className="text-teal-800">Recommended Care Step:</b> {fusionResult.clinical_action}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => runGatedFusion(undefined, true)}
                className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-xl bg-white hover:bg-emerald-50 border border-emerald-300 text-emerald-800 font-bold shadow-2xs transition"
              >
                <Save className="h-3.5 w-3.5" />
                Save Visit to Timeline
              </button>
              <button
                onClick={() => setActiveTab("booking")}
                className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-bold shadow-xs transition"
              >
                <CalendarCheck className="h-3.5 w-3.5" />
                Book Doctor →
              </button>
              <button
                onClick={handleDownloadPdfReport}
                className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold shadow-sm transition"
              >
                <Download className="h-3.5 w-3.5" />
                Visual PDF Report
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Clinical OOD Quality Alert / Save Toast / Loading Bar */}
      {errorAlert && (
        <div className="bg-amber-50 border-b border-amber-300 text-amber-950 px-4 py-2.5 text-xs font-bold">
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-amber-600 shrink-0" />
              <span>{errorAlert}</span>
            </div>
            <button onClick={() => setErrorAlert(null)} className="p-1 rounded hover:bg-amber-200/60">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {saveToast && (
        <div className="bg-emerald-600 text-white px-4 py-2 text-xs font-bold text-center">
          ✓ {saveToast}
        </div>
      )}

      {loadingMsg && (
        <div className="bg-teal-600 text-white text-xs py-1.5 px-4 text-center font-semibold flex items-center justify-center gap-2">
          <RefreshCw className="h-3.5 w-3.5 animate-spin" />
          {loadingMsg}
        </div>
      )}

      {/* Main Content Workspace */}
      <main className="max-w-7xl mx-auto w-full px-4 py-5 flex-1 space-y-5">
        {/* Editable Patient Intake Profile Bar (Tab 1) */}
        {activeTab === "screen" && (
          <div className="bg-white/95 border border-emerald-200 rounded-2xl p-3.5 shadow-2xs flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <UserCheck className="h-4 w-4 text-emerald-600" />
              <span className="text-xs font-extrabold text-slate-800">Active Patient Intake:</span>
            </div>
            <div className="flex flex-wrap items-center gap-2 flex-1 justify-end">
              <input
                type="text"
                value={patientId}
                onChange={(e) => setPatientId(e.target.value)}
                placeholder="Patient ID"
                className="w-28 text-xs font-mono font-bold px-2.5 py-1.5 rounded-xl border border-slate-200 bg-slate-50"
              />
              <input
                type="text"
                value={patientName}
                onChange={(e) => setPatientName(e.target.value)}
                placeholder="Patient Full Name"
                className="w-56 text-xs font-semibold px-2.5 py-1.5 rounded-xl border border-slate-200 bg-slate-50"
              />
              <input
                type="number"
                min={18}
                max={105}
                value={patientAge}
                onChange={(e) => setPatientAge(Number(e.target.value))}
                className="w-16 text-xs font-bold px-2 py-1.5 rounded-xl border border-slate-200 bg-slate-50"
                title="Patient Age"
              />
              <select
                value={patientSex}
                onChange={(e) => setPatientSex(e.target.value)}
                className="text-xs font-semibold px-2.5 py-1.5 rounded-xl border border-slate-200 bg-slate-50"
              >
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
              </select>
              <input
                type="text"
                value={visitLabel}
                onChange={(e) => setVisitLabel(e.target.value)}
                placeholder="Visit Label"
                className="w-48 text-xs px-2.5 py-1.5 rounded-xl border border-slate-200 bg-slate-50"
              />
            </div>
          </div>
        )}

        {/* TAB 1: 6-MODALITY INTERACTIVE BIOMARKER CAPTURE */}
        {activeTab === "screen" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* STEP 1: VOICE & SPEECH HARMONY */}
            <section className="rounded-2xl border border-emerald-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <div className="p-2 rounded-xl bg-emerald-100 text-emerald-700">
                      <Mic className="h-5 w-5" />
                    </div>
                    <div>
                      <span className="text-[10px] font-extrabold uppercase tracking-wider text-emerald-700">
                        Step 1 • Acoustic DSP Check (4s)
                      </span>
                      <h2 className="text-sm font-extrabold text-slate-900">Voice & Speech Harmony</h2>
                    </div>
                  </div>
                  {voiceResult && (
                    <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-300">
                      ✓ {voiceResult.biomarkers.dsp_engine}
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5 mb-2.5 bg-emerald-50/70 p-2 rounded-xl border border-emerald-200/70">
                  <button
                    onClick={handleRecordLiveMic}
                    disabled={isRecordingMic}
                    className={`flex items-center gap-1 text-xs px-3 py-1.5 rounded-xl font-bold shadow-2xs transition ${
                      isRecordingMic ? "bg-rose-500 text-white animate-pulse" : "bg-emerald-600 hover:bg-emerald-500 text-white"
                    }`}
                  >
                    <Mic className="h-3.5 w-3.5" />
                    {isRecordingMic ? `Listening... ${recordCountdown}s` : "Record My Voice (4s)"}
                  </button>

                  <label className="flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-xl bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 font-semibold cursor-pointer">
                    <Upload className="h-3.5 w-3.5 text-teal-600" />
                    Upload .WAV
                    <input
                      type="file"
                      accept=".wav,audio/wav"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) handleVoiceUploadOrPreset(undefined, f);
                        e.target.value = "";
                      }}
                    />
                  </label>

                  <button
                    onClick={() => handleVoiceUploadOrPreset("parkinsons")}
                    className="text-[11px] px-2 py-1 rounded-lg bg-white hover:bg-sky-50 text-sky-700 border border-sky-200 font-bold"
                  >
                    🧪 Sim PD Voice
                  </button>
                  <button
                    onClick={() => handleVoiceUploadOrPreset("alzheimers_mci")}
                    className="text-[11px] px-2 py-1 rounded-lg bg-white hover:bg-amber-50 text-amber-700 border border-amber-200 font-bold"
                  >
                    🧪 Sim MCI Voice
                  </button>
                </div>

                {/* Live Recording VU Level Meter */}
                {isRecordingMic && (
                  <div className="mb-2.5 bg-slate-900 rounded-xl p-2 flex items-center gap-2 text-xs text-emerald-300">
                    <span className="font-mono font-bold">MIC VU:</span>
                    <div className="flex-1 h-2.5 bg-slate-700 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-emerald-400 to-cyan-400 transition-all duration-75"
                        style={{ width: `${micLevelPct}%` }}
                      />
                    </div>
                    <span className="font-mono">{recordCountdown}s</span>
                  </div>
                )}

                {voiceResult && (
                  <>
                    <div className="rounded-xl overflow-hidden border border-slate-200 mb-2.5 bg-slate-900">
                      <img src={voiceResult.visual_xai_base64} alt="Voice Acoustic XAI" className="w-full h-32 object-cover" />
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 mb-2.5">
                      {[
                        { label: "Vocal Jitter", val: `${voiceResult.biomarkers.jitter_local_pct}%`, norm: "< 1.04%" },
                        { label: "Clarity (HNR)", val: `${voiceResult.biomarkers.hnr_db} dB`, norm: "> 20 dB" },
                        { label: "Pause Ratio", val: `${voiceResult.biomarkers.speech_pause_ratio_pct}%`, norm: "< 20%" },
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

              {voiceResult && (
                <div className="text-xs text-slate-700 bg-emerald-50/80 border border-emerald-200 rounded-xl p-2.5">
                  <span className="font-bold text-emerald-800">🎙️ Result: </span>
                  {voiceResult.interpretation}
                </div>
              )}
            </section>

            {/* STEP 2: FINE-MOTOR SPIRAL & FINGER TAPPING */}
            <section className="rounded-2xl border border-teal-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <div className="p-2 rounded-xl bg-teal-100 text-teal-700">
                      <Fingerprint className="h-5 w-5" />
                    </div>
                    <div>
                      <span className="text-[10px] font-extrabold uppercase tracking-wider text-teal-700">
                        Step 2 • Hand Kinematics (4–6 Hz FFT)
                      </span>
                      <h2 className="text-sm font-extrabold text-slate-900">Draw Spiral & Rapid Finger Tap</h2>
                    </div>
                  </div>
                  <div className="flex gap-1">
                    <button
                      onClick={() => {
                        setSpiralPoints([]);
                        setTapTimestamps([]);
                      }}
                      className="text-[11px] px-2 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold"
                    >
                      Clear
                    </button>
                    <button
                      onClick={() => handleAnalyzeLiveMotor()}
                      className="text-[11px] px-2.5 py-1 rounded-lg bg-teal-600 hover:bg-teal-500 text-white font-bold"
                    >
                      Analyze Drawing
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                  <div className="flex flex-col items-center bg-teal-50/50 border border-teal-200 rounded-xl p-2">
                    <div className="text-[10px] font-bold text-teal-800 mb-1">
                      Draw spiral here ({spiralPoints.length} pts)
                    </div>
                    <canvas
                      ref={canvasRef}
                      width={360}
                      height={360}
                      onPointerDown={handleCanvasPointerDown}
                      onPointerMove={handleCanvasPointerMove}
                      onPointerUp={handleCanvasPointerUp}
                      className="w-36 h-36 rounded-xl border border-teal-300 cursor-crosshair touch-none"
                    />
                  </div>

                  <div className="flex flex-col justify-between bg-slate-50 border border-slate-200 rounded-xl p-2">
                    {motorResult?.visual_xai_base64 && (
                      <div className="flex flex-col items-center">
                        <div className="text-[10px] font-bold text-slate-600 mb-1">AI Tremor Saliency Map</div>
                        <img
                          src={motorResult.visual_xai_base64}
                          alt="Spiral Kinematic Heatmap"
                          className="w-28 h-28 rounded-lg border border-slate-300 object-contain"
                        />
                      </div>
                    )}
                    <div className="mt-1.5 flex items-center justify-between bg-white p-2 rounded-xl border border-teal-200">
                      <div>
                        <div className="text-[11px] font-extrabold text-slate-900">Tap Test ({tapTimestamps.length})</div>
                        <div className="text-[9px] text-slate-500">Tap 15+ times fast!</div>
                      </div>
                      <button
                        onClick={() => setTapTimestamps((prev) => [...prev, performance.now()])}
                        className="px-2.5 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-500 active:scale-95 text-white text-[11px] font-extrabold transition"
                      >
                        TAP!
                      </button>
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-1.5 mb-2.5">
                  <button
                    onClick={() => handleAnalyzeLiveMotor("parkinsons")}
                    className="text-[11px] px-2.5 py-1 rounded-lg bg-sky-50 hover:bg-sky-100 text-sky-800 border border-sky-200 font-bold"
                  >
                    🧪 Sim Parkinson&apos;s Shaky Spiral
                  </button>
                  <button
                    onClick={() => handleAnalyzeLiveMotor("healthy")}
                    className="text-[11px] px-2.5 py-1 rounded-lg bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 font-bold"
                  >
                    🧪 Sim Smooth Spiral
                  </button>
                </div>
              </div>

              {motorResult && (
                <div className="text-xs text-slate-700 bg-teal-50/80 border border-teal-200 rounded-xl p-2.5">
                  <span className="font-bold text-teal-800">✍️ Result: </span>
                  {motorResult.interpretation}
                </div>
              )}
            </section>

            {/* STEP 3: MEMORY FLASH GRID & TRAIL-MAKING */}
            <section className="rounded-2xl border border-sky-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <div className="p-2 rounded-xl bg-sky-100 text-sky-700">
                      <Clock className="h-5 w-5" />
                    </div>
                    <div>
                      <span className="text-[10px] font-extrabold uppercase tracking-wider text-sky-700">
                        Step 3 • Cognitive & Prodromal Battery
                      </span>
                      <h2 className="text-sm font-extrabold text-slate-900">3x3 Memory Grid & Speed Trail</h2>
                    </div>
                  </div>
                  <button
                    onClick={handleAnalyzeCognitive}
                    className="text-[11px] px-3 py-1.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-bold"
                  >
                    Evaluate Score
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                  <div className="bg-sky-50/60 border border-sky-200 rounded-xl p-2.5 flex flex-col justify-between">
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[11px] font-extrabold text-slate-800">🧩 Memory Grid</span>
                      <button
                        onClick={startMemoryFlashGame}
                        className="text-[10px] px-2 py-0.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold"
                      >
                        Flash Tiles
                      </button>
                    </div>
                    <div className="grid grid-cols-3 gap-1 my-1 max-w-[118px] mx-auto">
                      {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((tile) => {
                        const isTarget = memoryTargetTiles.includes(tile);
                        const isPicked = memorySelected.includes(tile);
                        const showGreen = (memoryFlashing && isTarget) || (isPicked && isTarget);
                        const showAmber = isPicked && !isTarget;
                        return (
                          <button
                            key={tile}
                            onClick={() => handleMemoryTileClick(tile)}
                            className={`h-8 w-8 rounded-lg border font-bold text-xs transition ${
                              showGreen
                                ? "bg-emerald-500 border-emerald-600 text-white scale-105"
                                : showAmber
                                ? "bg-amber-400 border-amber-500 text-white"
                                : "bg-white hover:bg-sky-100 border-sky-200 text-slate-400"
                            }`}
                          >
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
                          <button
                            key={node}
                            onClick={() => handleTrailNodeClick(node)}
                            className={`h-8 w-8 rounded-full text-xs font-extrabold border transition ${
                              done
                                ? "bg-emerald-500 border-emerald-600 text-white"
                                : isNext
                                ? "bg-sky-600 border-sky-700 text-white ring-2 ring-sky-300 animate-pulse"
                                : "bg-white border-indigo-200 text-slate-700"
                            }`}
                          >
                            {node}
                          </button>
                        );
                      })}
                    </div>
                    <div className="text-[10px] text-center text-indigo-800 font-semibold">
                      Recall: <b>{cogInput.delayed_recall_pct}%</b>
                    </div>
                  </div>
                </div>

                <div className="bg-slate-50 p-2 rounded-xl border border-slate-200 grid grid-cols-2 gap-1.5 text-[11px] mb-2.5">
                  {[
                    { key: "rem_sleep_disorder", label: "REM sleep restlessness" },
                    { key: "olfactory_loss_hyposmia", label: "Reduced sense of smell" },
                    { key: "word_finding_difficulty", label: "Word-finding pauses" },
                    { key: "visual_or_motor_fatigue", label: "Visual/motor fatigue" },
                  ].map((item) => (
                    <label key={item.key} className="flex items-center gap-1.5 text-slate-700 font-medium cursor-pointer">
                      <input
                        type="checkbox"
                        checked={(cogInput as any)[item.key]}
                        onChange={(e) => setCogInput({ ...cogInput, [item.key]: e.target.checked })}
                        className="accent-emerald-600"
                      />
                      {item.label}
                    </label>
                  ))}
                </div>
              </div>

              {cognitiveResult && (
                <div className="text-xs text-slate-700 bg-sky-50/80 border border-sky-200 rounded-xl p-2.5">
                  <span className="font-bold text-sky-800">🧩 Result: </span>
                  {cognitiveResult.interpretation}
                </div>
              )}
            </section>

            {/* STEP 4: STRUCTURAL & FLAIR BRAIN MRI + OOD SAFETY GUARDRAIL + TOGGLEABLE SALIENCY */}
            <section className="rounded-2xl border border-indigo-200/90 bg-white p-4 shadow-xs flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <div className="p-2 rounded-xl bg-indigo-100 text-indigo-700">
                      <Layers className="h-5 w-5" />
                    </div>
                    <div>
                      <span className="text-[10px] font-extrabold uppercase tracking-wider text-indigo-700">
                        Step 4 • Optional MRI (OOD Protected)
                      </span>
                      <h2 className="text-sm font-extrabold text-slate-900">Brain MRI & ROI Saliency Overlay</h2>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <label className="flex items-center gap-1 text-[11px] px-2.5 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-bold cursor-pointer">
                      <Upload className="h-3 w-3" />
                      Upload MRI
                      <input
                        type="file"
                        accept="image/png,image/jpeg"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) handleMriUploadOrPreset(undefined, f);
                          e.target.value = "";
                        }}
                      />
                    </label>
                    {mriResult && (
                      <button
                        onClick={() => {
                          setMriResult(null);
                          runGatedFusion({ mri: null });
                        }}
                        className="text-[11px] px-2 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold"
                      >
                        Skip MRI
                      </button>
                    )}
                  </div>
                </div>

                {mriResult ? (
                  <>
                    <div className="grid grid-cols-2 gap-2.5 mb-2.5">
                      <div className="bg-slate-900 border border-slate-200 rounded-xl p-2 flex flex-col items-center">
                        <span className="text-[10px] text-slate-300 mb-1">Original Axial Slice</span>
                        <img src={mriResult.raw_mri_base64} alt="Raw Brain MRI" className="w-32 h-32 rounded-lg object-contain" />
                      </div>
                      <div className="bg-slate-900 border border-indigo-300 rounded-xl p-2 flex flex-col items-center">
                        <div className="flex items-center justify-between w-full mb-1 px-1">
                          <span className="text-[10px] text-emerald-300 font-bold">
                            {showMriGradCam ? "ROI Saliency Overlay" : "Unmasked MRI"}
                          </span>
                          <button
                            onClick={() => setShowMriGradCam(!showMriGradCam)}
                            className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-600 text-white font-bold flex items-center gap-1"
                          >
                            <Eye className="h-2.5 w-2.5" />
                            Toggle
                          </button>
                        </div>
                        <img
                          src={showMriGradCam ? mriResult.visual_xai_base64 : mriResult.raw_mri_base64}
                          alt="Brain MRI Saliency"
                          className="w-32 h-32 rounded-lg object-contain"
                        />
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-1.5 mb-2.5">
                      <button
                        onClick={() => handleMriUploadOrPreset("alzheimers_mci")}
                        className="text-[11px] px-2 py-1 rounded-lg bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 font-bold"
                      >
                        🧪 Sim Alzheimer&apos;s MRI
                      </button>
                      <button
                        onClick={() => handleMriUploadOrPreset("ms")}
                        className="text-[11px] px-2 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-800 border border-indigo-200 font-bold"
                      >
                        🧪 Sim MS Lesions MRI
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="h-48 rounded-xl border-2 border-dashed border-emerald-300 bg-emerald-50/40 flex flex-col items-center justify-center p-4 text-center mb-2.5">
                    <Sun className="h-7 w-7 text-emerald-600 mb-1.5" />
                    <div className="text-xs font-extrabold text-slate-800 mb-1">
                      At-Home Digital Mode (No MRI Required!)
                    </div>
                    <p className="text-[11px] text-slate-600 mb-2.5">
                      OOD Safety Guardrail rejects non-MRI photos automatically. Click below to simulate a clinical scan:
                    </p>
                    <button
                      onClick={() => handleMriUploadOrPreset(activeCohortProfile)}
                      className="text-xs px-3 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-bold"
                    >
                      + Simulate Hospital Brain MRI ({activeCohortProfile.toUpperCase()})
                    </button>
                  </div>
                )}
              </div>

              {mriResult && (
                <div className="text-xs text-slate-700 bg-indigo-50/80 border border-indigo-200 rounded-xl p-2.5">
                  <span className="font-bold text-indigo-800">🧠 Result: </span>
                  {mriResult.interpretation}
                </div>
              )}
            </section>

            {/* INNOVATION 1: PICTURE-DESCRIPTION SPEECH NLP */}
            <SpeechNlpCard
              transcript={nlpTranscript}
              setTranscript={setNlpTranscript}
              speechNlpResult={speechNlpResult}
              onAnalyze={handleAnalyzeSpeechNlp}
            />

            {/* INNOVATION 2: OCULOMOTOR SACCADIC EYE-TRACKING & BLINK RATE */}
            <OculomotorCard
              oculoInput={oculoInput}
              setOculoInput={setOculoInput}
              oculomotorResult={oculomotorResult}
              onAnalyze={handleAnalyzeOculomotor}
            />
          </div>
        )}

        {/* TAB 2: AI CARE COMPANION, COUNTERFACTUAL SIMULATOR & EXPLAINABLE AI */}
        {activeTab === "fusion" && fusionResult && (
          <div className="space-y-5">
            {/* Interactive What-If Counterfactual Simulator */}
            <CounterfactualSimulator
              activeBranches={{
                voice: voiceResult,
                motor: motorResult,
                cognitive: cognitiveResult,
                speech_nlp: speechNlpResult,
                oculomotor: oculomotorResult,
                mri: mriResult,
              }}
              onSimulateSubset={handleCounterfactualToggle}
            />

            {/* AI Care Companion Plain-English Assistant */}
            <div className="rounded-2xl border border-emerald-300 bg-gradient-to-r from-emerald-50 via-teal-50 to-sky-50 p-5 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                <div className="flex items-center gap-2.5">
                  <div className="p-2.5 rounded-xl bg-emerald-600 text-white">
                    <HeartHandshake className="h-5 w-5" />
                  </div>
                  <div>
                    <h2 className="text-base font-extrabold text-slate-900">Ask Your NeuroEarly AI Care Companion</h2>
                    <p className="text-xs text-slate-600">
                      Compassionate plain-English summaries alongside full calibrated clinical XAI evidence
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    { id: "summary", label: "💬 What do my results mean?" },
                    { id: "habits", label: "🌱 Daily brain-wellness habits" },
                    { id: "next", label: "🧭 How do I book a doctor?" },
                  ].map((q) => (
                    <button
                      key={q.id}
                      onClick={() => setCompanionQuestion(q.id as any)}
                      className={`text-xs px-3 py-1.5 rounded-xl font-bold border transition ${
                        companionQuestion === q.id
                          ? "bg-emerald-600 text-white border-emerald-600"
                          : "bg-white text-slate-700 border-emerald-200 hover:bg-emerald-100/50"
                      }`}
                    >
                      {q.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="bg-white/95 border border-emerald-200 rounded-xl p-4 text-xs sm:text-sm text-slate-700 leading-relaxed">
                {companionQuestion === "summary" && (
                  <div>
                    <b className="text-emerald-800">Plain-English Summary: </b>
                    Using Centered-LLR Gated Fusion across <b>{fusionResult.modalities_used.join(", ").toUpperCase()}</b>{" "}
                    (<b>{fusionResult.confidence_score}% confidence</b>), your result aligns with{" "}
                    <b>{fusionResult.primary_finding}</b>.{" "}
                    {isHealthyTop
                      ? "Your voice clarity, fine-motor smoothness, memory recall, speech fluency, and saccadic reflexes are well balanced!"
                      : "Detecting subtle shifts early empowers proactive lifestyle habits and targeted specialist guidance."}
                  </div>
                )}
                {companionQuestion === "habits" && (
                  <div>
                    <b className="text-emerald-800">Daily Brain Vitality Boosters: </b>
                    1) 30 mins of daily brisk walking or rhythmic exercise boosts BDNF neuroplasticity; 2) Singing, reading aloud, and handwriting keep vocal-motor pathways crisp; 3) 7–8 hours of deep sleep and omega-3 rich nutrition support overnight glymphatic clearance.
                  </div>
                )}
                {companionQuestion === "next" && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span>
                      <b className="text-emerald-800">Book Your Doctor Consultation: </b>
                      Open <b>Tab 5 (Book Doctor Appointment — MedCare Agent)</b> on the top navbar, click{" "}
                      <b>&quot;Copy My Screening Summary&quot;</b>, and paste it into the MedCare chatbot to schedule your visit!
                    </span>
                    <button
                      onClick={() => setActiveTab("booking")}
                      className="text-xs px-3 py-1.5 rounded-xl bg-teal-600 hover:bg-teal-500 text-white font-bold"
                    >
                      Go to Tab 5 (MedCare Agent) →
                    </button>
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              {/* Left 2 Cols: Calibrated Differential Profile */}
              <div className="lg:col-span-2 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
                <h3 className="text-sm font-extrabold text-slate-900 mb-3">
                  Centered-LLR Multimodal Disease Probabilities (with 95% Conformal CI)
                </h3>
                <div className="space-y-3">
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
                          <span className="font-extrabold text-slate-900">
                            {prob.toFixed(1)}%{" "}
                            <span className="text-[11px] font-normal text-slate-500 font-mono">
                              (95% CI: {ci.ci_lower}%–{ci.ci_upper}%)
                            </span>
                          </span>
                        </div>
                        <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full ${item.barColor} rounded-full transition-all duration-500`}
                            style={{ width: `${Math.min(100, prob)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Right Col: Modality Gate Weights & Next-Best-Test */}
              <div className="space-y-5">
                <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
                  <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-700 mb-2">
                    Dynamic Modality Attention Gates (g_m)
                  </h3>
                  <div className="space-y-1.5">
                    {["voice", "motor", "cognitive", "speech_nlp", "oculomotor", "mri"].map((mod) => {
                      const w = fusionResult.modality_gate_weights[mod];
                      return (
                        <div key={mod} className="flex items-center justify-between bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 text-xs">
                          <span className="font-bold uppercase text-slate-700">{mod.replace("_", " ")}</span>
                          {w !== undefined ? (
                            <span className="text-emerald-700 font-mono font-extrabold">{(w * 100).toFixed(1)}%</span>
                          ) : (
                            <span className="text-slate-400 italic text-[11px]">Masked</span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="rounded-2xl border border-teal-300 bg-teal-50/70 p-4 shadow-xs">
                  <div className="text-[11px] font-extrabold uppercase text-teal-800 mb-1">
                    ✨ Active Next-Best-Test Triage
                  </div>
                  <div className="text-xs font-extrabold text-slate-900 mb-1">{fusionResult.next_best_test.title}</div>
                  <p className="text-[11px] text-slate-700">{fusionResult.next_best_test.reason}</p>
                </div>
              </div>
            </div>

            {/* Bottom: Cross-Modal Biomarker Attribution Table */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-extrabold text-slate-900">
                  Explainable AI (XAI) — Standardized Z-Score Biomarker Attribution Table
                </h3>
                <button
                  onClick={handleDownloadPdfReport}
                  className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold"
                >
                  <FileText className="h-3.5 w-3.5" />
                  Export Visual PDF
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 bg-slate-50">
                      <th className="py-2 px-3">Modality</th>
                      <th className="py-2 px-3">Biomarker</th>
                      <th className="py-2 px-3">Measured Value</th>
                      <th className="py-2 px-3">Healthy Goal</th>
                      <th className="py-2 px-3">Pathway</th>
                      <th className="py-2 px-3">Attribution</th>
                    </tr>
                  </thead>
                  <tbody>
                    {fusionResult.top_biomarker_attributions.map((b: any, i: number) => (
                      <tr key={i} className="border-b border-slate-100">
                        <td className="py-2 px-3 font-mono font-extrabold text-teal-700">{b.modality}</td>
                        <td className="py-2 px-3 font-bold text-slate-900">{b.feature}</td>
                        <td className="py-2 px-3 font-mono font-bold">{b.value}</td>
                        <td className="py-2 px-3 text-slate-500">{b.norm_range}</td>
                        <td className="py-2 px-3 text-slate-700">{b.target_condition}</td>
                        <td className="py-2 px-3">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] font-bold ${
                              b.status === "critical"
                                ? "bg-amber-100 text-amber-900"
                                : b.status === "borderline"
                                ? "bg-sky-100 text-sky-900"
                                : "bg-emerald-100 text-emerald-800"
                            }`}
                          >
                            {b.status === "normal" ? "✓ Optimal" : b.status.toUpperCase()} (Z={b.impact_score > 0 ? `+${b.impact_score}` : b.impact_score})
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: LONGITUDINAL BRAIN DIGITAL TWIN WITH INTERACTIVE PROGRESSION CHART */}
        {activeTab === "longitudinal" && (
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-5">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 space-y-2 shadow-xs">
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-teal-800 mb-2">
                Tracked Patients (SQLite DB)
              </h3>
              {patientsHistory.map((p) => (
                <button
                  key={p.id}
                  onClick={() => setSelectedHistoryPatientId(p.id)}
                  className={`w-full text-left p-3 rounded-xl border transition ${
                    selectedHistoryPatientId === p.id
                      ? "bg-emerald-600 border-emerald-600 text-white shadow-xs"
                      : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-emerald-50"
                  }`}
                >
                  <div className="text-xs font-extrabold">{p.full_name}</div>
                  <div className="text-[11px] opacity-80">
                    {p.id} • {p.age}y {p.sex} • {p.visits?.length || 0} Visits
                  </div>
                </button>
              ))}
            </div>

            <div className="lg:col-span-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              {activePatientHistory && (
                <>
                  <div className="mb-3">
                    <h2 className="text-base font-extrabold text-slate-900">{activePatientHistory.full_name}</h2>
                    <p className="text-xs text-slate-500">{activePatientHistory.clinical_notes}</p>
                  </div>

                  {/* Innovation 3: Interactive Multi-Visit SVG Trend Line Chart */}
                  <LongitudinalTrendChart visits={activePatientHistory.visits || []} />

                  <div className="space-y-3">
                    {activePatientHistory.visits?.map((v: any, idx: number) => (
                      <div key={idx} className="bg-slate-50 border border-slate-200 rounded-xl p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                          <span className="text-xs font-extrabold px-2.5 py-0.5 rounded-lg bg-emerald-100 text-emerald-800">
                            {v.visit_label}
                          </span>
                          <span className="text-xs font-bold text-slate-800">{v.primary_finding}</span>
                          <span className="text-[11px] font-mono text-slate-500">
                            Confidence: {v.confidence_score}% (±{v.uncertainty_pct}%)
                          </span>
                        </div>
                        <div className="grid grid-cols-4 gap-2">
                          {[
                            { k: "healthy", label: "Optimal Wellness", c: "text-emerald-700" },
                            { k: "alzheimers_mci", label: "MCI / AD", c: "text-amber-700" },
                            { k: "parkinsons", label: "Parkinson's", c: "text-sky-700" },
                            { k: "ms", label: "MS", c: "text-indigo-700" },
                          ].map((d) => (
                            <div key={d.k} className="bg-white border border-slate-200 rounded-lg p-2">
                              <div className="text-[10px] text-slate-500">{d.label}</div>
                              <div className={`text-xs font-extrabold ${d.c}`}>{v.disease_risks[d.k]}%</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* TAB 4: LIVE COMPUTED ML AUDIT, 4x4 CONFUSION MATRICES & REAL HOLD-OUT ABLATION */}
        {activeTab === "metrics" && metricsData && (
          <div className="space-y-5">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <h2 className="text-base font-extrabold text-slate-900 mb-1">
                All 6 Specialist ML Models — Accuracy, Generalization & ECE Calibration Audit
              </h2>
              <p className="text-xs text-slate-500 mb-3">
                100% live computed on N=9,600 paired records (1,248 Train / 352 Unseen Test per branch) with 5-Fold Stratified CV & Platt Sigmoid Calibration
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 bg-slate-50">
                      <th className="py-2 px-3">Specialist Branch</th>
                      <th className="py-2 px-3">Train Acc</th>
                      <th className="py-2 px-3">Unseen Test Acc</th>
                      <th className="py-2 px-3">5-Fold CV</th>
                      <th className="py-2 px-3">ROC-AUC</th>
                      <th className="py-2 px-3">Real ECE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metricsData.specialist_branches.map((b: any, i: number) => (
                      <tr key={i} className="border-b border-slate-100">
                        <td className="py-2.5 px-3 font-extrabold text-slate-900">{b.branch}</td>
                        <td className="py-2.5 px-3 font-mono font-bold">{b.train_accuracy_pct}%</td>
                        <td className="py-2.5 px-3 font-mono text-emerald-700 font-extrabold">{b.accuracy_pct}%</td>
                        <td className="py-2.5 px-3 font-mono text-teal-700 font-bold">
                          {b.cv_5fold_mean_pct}% ±{b.cv_5fold_std_pct}%
                        </td>
                        <td className="py-2.5 px-3 font-mono text-sky-700 font-extrabold">{b.roc_auc}</td>
                        <td className="py-2.5 px-3 font-mono font-bold">{b.ece_calibration}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Real Computed 5-Tier Hold-Out Ablation Study */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <h2 className="text-base font-extrabold text-slate-900 mb-1">
                Real Computed Missing-Modality Ablation Study (N=352 Paired Unseen Hold-Out Patients)
              </h2>
              <p className="text-xs text-slate-500 mb-3">
                Directly executed by running Centered-LLR Gated Fusion across all 5 progressive modality tiers — zero hardcoded numbers
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 bg-slate-50">
                      <th className="py-2 px-3">Progressive Modality Tier</th>
                      <th className="py-2 px-3">4-Class Accuracy</th>
                      <th className="py-2 px-3">Weighted ROC-AUC</th>
                      <th className="py-2 px-3">Screening Sensitivity</th>
                      <th className="py-2 px-3">Specificity</th>
                      <th className="py-2 px-3">Mean Uncertainty</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metricsData.ablation_study.map((a: any, i: number) => (
                      <tr key={i} className="border-b border-slate-100">
                        <td className="py-2.5 px-3 font-extrabold text-slate-900">{a.configuration}</td>
                        <td className="py-2.5 px-3 font-mono text-emerald-700 font-extrabold">{a.accuracy_pct}%</td>
                        <td className="py-2.5 px-3 font-mono text-sky-700 font-extrabold">{a.roc_auc}</td>
                        <td className="py-2.5 px-3 font-mono text-teal-700 font-bold">{a.sensitivity_pct}%</td>
                        <td className="py-2.5 px-3 font-mono text-teal-700 font-bold">{a.specificity_pct}%</td>
                        <td className="py-2.5 px-3 font-mono text-amber-700 font-bold">±{a.uncertainty_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Real 4x4 Hold-Out Confusion Matrices Grid */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <h2 className="text-base font-extrabold text-slate-900 mb-1">
                Unseen Hold-Out 4x4 Confusion Matrices (HC / MCI / PD / MS)
              </h2>
              <p className="text-xs text-slate-500 mb-4">
                Diagonal cells highlight exact test classifications (88 hold-out patients per class)
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {metricsData.specialist_branches.map((b: any, idx: number) => (
                  <div key={idx} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                    <div className="text-xs font-extrabold text-slate-800 mb-2 truncate">{b.branch}</div>
                    {b.confusion_matrix && (
                      <table className="w-full text-center text-[11px] font-mono border-collapse">
                        <thead>
                          <tr className="text-slate-500">
                            <th className="p-1">T \ P</th>
                            <th className="p-1">HC</th>
                            <th className="p-1">MCI</th>
                            <th className="p-1">PD</th>
                            <th className="p-1">MS</th>
                          </tr>
                        </thead>
                        <tbody>
                          {["HC", "MCI", "PD", "MS"].map((lbl, rIdx) => (
                            <tr key={lbl}>
                              <td className="p-1 font-bold text-slate-600">{lbl}</td>
                              {b.confusion_matrix[rIdx]?.map((val: number, cIdx: number) => (
                                <td
                                  key={cIdx}
                                  className={`p-1.5 rounded border border-white font-bold ${
                                    rIdx === cIdx
                                      ? "bg-emerald-500/85 text-white"
                                      : val > 5
                                      ? "bg-amber-200 text-amber-950"
                                      : "bg-white text-slate-500"
                                  }`}
                                >
                                  {val}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: DEDICATED MEDCARE DOCTOR APPOINTMENT BOOKING AGENT PAGE */}
        {activeTab === "booking" && (
          <div className="rounded-2xl border-2 border-teal-300 bg-white shadow-md overflow-hidden flex flex-col">
            <div className="bg-gradient-to-r from-emerald-600 via-teal-600 to-sky-600 px-5 py-3.5 text-white flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <MessageSquareHeart className="h-6 w-6 text-white" />
                <div>
                  <h2 className="text-sm sm:text-base font-extrabold">
                    MedCare AI — Doctor Appointment Booking & Care Assistant
                  </h2>
                  <p className="text-xs text-emerald-100">
                    Copy your NeuroEarly AI 6-modality summary below and chat with MedCare AI to book your specialist consultation
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {fusionResult && (
                  <button
                    onClick={handleCopySummaryForMedcare}
                    className="flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-xl bg-white text-teal-900 hover:bg-emerald-50 font-extrabold shadow-xs transition"
                  >
                    {copiedSummary ? <Check className="h-4 w-4 text-emerald-600" /> : <Copy className="h-4 w-4 text-teal-700" />}
                    {copiedSummary ? "Copied! Paste into Chat Below" : "Copy My Screening Summary for Chat"}
                  </button>
                )}
                <a
                  href={MEDCARE_AGENT_URL}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-xl bg-white/20 hover:bg-white/30 text-white font-bold transition"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  Open in New Tab
                </a>
              </div>
            </div>

            {fusionResult && (
              <div className="bg-teal-50/90 border-b border-teal-200 px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-teal-950">
                <div>
                  <b>Ready to Share:</b> {patientName} ({patientAge}y {patientSex}) • {fusionResult.primary_finding} (Confidence:{" "}
                  {fusionResult.confidence_score}%)
                </div>
                <span className="text-[11px] text-teal-700 font-semibold">
                  Click &quot;Copy My Screening Summary for Chat&quot; and paste into MedCare AI below!
                </span>
              </div>
            )}

            <div className="w-full h-[720px] bg-slate-50">
              <iframe
                src={MEDCARE_AGENT_URL}
                title="MedCare AI Doctor Appointment Agent"
                className="w-full h-full border-0"
                allow="microphone; geolocation"
              />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
