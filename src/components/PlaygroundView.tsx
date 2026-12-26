import { useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Copy,
  Play,
  Square,
} from "lucide-react";
import { api } from "../api";
import { LipCropper, renderGrayToCanvas } from "../lib/lipCropper";
import { getFaceLandmarker } from "../lib/mediapipeTracker";
import type { AppSettings, EngineStatus, SetupStatus } from "../types";

interface Props {
  setup: SetupStatus | null;
  settings: AppSettings;
  engine: EngineStatus;
  partialText: string;
  finalText: string;
  recording: boolean;
  onToggleRecord: () => void;
  onStartEngine: () => Promise<void>;
  onStopEngine: () => Promise<void>;
}

export function PlaygroundView({
  setup,
  settings,
  engine,
  partialText,
  finalText,
  recording,
  onToggleRecord,
  onStartEngine,
  onStopEngine,
}: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const lipCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const faceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const cropperRef = useRef(new LipCropper());
  const lastSendRef = useRef(0);
  const recordingRef = useRef(recording);
  recordingRef.current = recording;
  const engineReadyRef = useRef(engine.ready);
  engineReadyRef.current = engine.ready;
  const sentCountRef = useRef(0);

  const [previewOn, setPreviewOn] = useState(false);
  const [faceFound, setFaceFound] = useState(false);
  const [sentCount, setSentCount] = useState(0);
  const [statusMsg, setStatusMsg] = useState("Camera off");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (recording) {
      sentCountRef.current = 0;
      setSentCount(0);
      lastSendRef.current = 0;
    }
  }, [recording]);

  const canStartEngine = Boolean(setup?.runtimeReady && setup?.modelsReady);

  const stopPreview = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    cropperRef.current.reset();
    setPreviewOn(false);
    setFaceFound(false);
    setStatusMsg("Camera off");
  };

  const startPreview = async () => {
    try {
      setStatusMsg("Loading MediaPipe FaceLandmarker...");
      const landmarker = await getFaceLandmarker(setup?.landmarksPath);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: settings.cameraId
          ? { deviceId: { exact: settings.cameraId }, width: 640, height: 480 }
          : { width: 640, height: 480 },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();
      setPreviewOn(true);
      setStatusMsg("Tracking active (Option A frontend crops)");

      let lastVideoTime = -1;
      const tick = () => {
        if (!videoRef.current || !streamRef.current) return;
        const v = videoRef.current;
        if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
          lastVideoTime = v.currentTime;
          const nowMs = performance.now();
          const res = landmarker.detectForVideo(v, nowMs);
          const lm = res.faceLandmarks?.[0];
          if (lm) {
            setFaceFound(true);
            const crop = cropperRef.current.process(v, lm);
            if (crop) {
              if (lipCanvasRef.current) renderGrayToCanvas(crop.lip, lipCanvasRef.current);
              if (faceCanvasRef.current) renderGrayToCanvas(crop.face, faceCanvasRef.current);
              // Stream at ~25 fps while recording and engine is ready
              if (
                recordingRef.current &&
                engineReadyRef.current &&
                nowMs - lastSendRef.current >= 38
              ) {
                lastSendRef.current = nowMs;
                sentCountRef.current += 1;
                if (sentCountRef.current % 5 === 0 || sentCountRef.current === 1) {
                  setSentCount(sentCountRef.current);
                }
                api.pushCrop(nowMs * 1000, crop.energy, crop.packed).catch((err) => {
                  console.error("[pushCrop failed]", err);
                });
              }
            }
          } else {
            setFaceFound(false);
          }
        }
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      setStatusMsg(`Camera/MediaPipe error: ${String(err)}`);
    }
  };

  useEffect(() => {
    return () => stopPreview();
  }, []);

  const copyFinal = async () => {
    if (!finalText) return;
    await api.copyOrPasteText(finalText, false);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };

  const hotkeyLabel =
    settings.hotkey === "right_alt"
      ? "Right Alt"
      : settings.hotkey === "f9"
        ? "F9"
        : "Right Ctrl";

  return (
    <div className="mx-auto max-w-4xl space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">Playground</h1>
          <p className="mt-1 text-sm text-zinc-400">
            Hold <kbd className="rounded bg-zinc-800 px-1.5 py-0.5 text-xs text-zinc-200">{hotkeyLabel}</kbd> anywhere to dictate silently, or double-tap for hands-free.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {engine.running ? (
            <button
              onClick={onStopEngine}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop Engine
            </button>
          ) : (
            <button
              disabled={!canStartEngine}
              onClick={onStartEngine}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Start Engine
            </button>
          )}
          <button
            onClick={previewOn ? stopPreview : startPreview}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
          >
            {previewOn ? <CameraOff className="h-3.5 w-3.5" /> : <Camera className="h-3.5 w-3.5" />}
            {previewOn ? "Stop Camera" : "Start Camera"}
          </button>
        </div>
      </div>

      {!canStartEngine && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          Finish downloading the Python CUDA runtime and FLARE Large model in <strong>Settings</strong> before starting the engine.
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-[1fr_240px]">
        <div className="relative overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950">
          <video
            ref={videoRef}
            muted
            playsInline
            className="aspect-video w-full -scale-x-100 object-cover"
          />
          {!previewOn && (
            <div className="absolute inset-0 flex items-center justify-center text-xs text-zinc-500">
              {statusMsg}
            </div>
          )}
          {previewOn && (
            <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/65 px-2.5 py-1 text-[11px] backdrop-blur">
              <span
                className={`h-2 w-2 rounded-full ${
                  recording
                    ? "animate-pulse bg-rose-500"
                    : faceFound
                      ? "bg-emerald-400"
                      : "bg-amber-400"
                }`}
              />
              <span className="text-zinc-200">
                {recording
                  ? `Listening... (${sentCount} frames)`
                  : faceFound
                    ? "Face locked"
                    : "Looking for face"}
              </span>
            </div>
          )}
        </div>

        {/* Debug 96x96 Option A Crop Previews */}
        <div className="flex flex-col gap-3 rounded-xl border border-zinc-800 bg-zinc-900/70 p-3">
          <div className="text-xs font-medium text-zinc-300">FLARE Input Crops (96×96)</div>
          <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-1">
            <div>
              <div className="mb-1 text-[11px] text-zinc-500">Lip Crop (aligned)</div>
              <canvas
                ref={lipCanvasRef}
                width={96}
                height={96}
                className="aspect-square w-full rounded-lg border border-zinc-800 bg-black"
              />
            </div>
            <div>
              <div className="mb-1 text-[11px] text-zinc-500">Face Crop (aligned)</div>
              <canvas
                ref={faceCanvasRef}
                width={96}
                height={96}
                className="aspect-square w-full rounded-lg border border-zinc-800 bg-black"
              />
            </div>
          </div>
          <button
            disabled={!previewOn || !engine.ready}
            onClick={onToggleRecord}
            className={`mt-auto rounded-lg px-3 py-2 text-xs font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40 ${
              recording ? "bg-rose-600 hover:bg-rose-500" : "bg-indigo-600 hover:bg-indigo-500"
            }`}
          >
            {recording ? "Stop & Transcribe" : "Test Dictation"}
          </button>
        </div>
      </div>

      {/* Transcript output */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-400">Transcript</span>
          <button
            disabled={!finalText}
            onClick={copyFinal}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
          >
            <Copy className="h-3 w-3" />
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
        <div className="min-h-14 text-base text-white">
          {partialText ? (
            <span className="text-zinc-300">{partialText}</span>
          ) : finalText ? (
            <span>{finalText}</span>
          ) : (
            <span className="text-sm text-zinc-600">
              Your words will appear here as you silently speak.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
