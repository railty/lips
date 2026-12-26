import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "../api";
import type { AppSettings, GpuInfo, SetupEvent, SetupStatus } from "../types";

interface Props {
  gpu: GpuInfo | null;
  setup: SetupStatus | null;
  settings: AppSettings;
  onRefreshGpu: () => Promise<void>;
  onRefreshSetup: () => Promise<void>;
  onSaveSettings: (s: AppSettings) => Promise<void>;
}

export function SettingsView({
  gpu,
  setup,
  settings,
  onRefreshGpu,
  onRefreshSetup,
  onSaveSettings,
}: Props) {
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [busyTask, setBusyTask] = useState<"runtime" | "models" | "remove" | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const [stageText, setStageText] = useState("");
  const [percent, setPercent] = useState<number | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [taskError, setTaskError] = useState<string | null>(null);

  const gpuOk = Boolean(gpu?.meetsRequirement);

  useEffect(() => {
    navigator.mediaDevices
      ?.enumerateDevices()
      .then((list) => setCameras(list.filter((d) => d.kind === "videoinput")))
      .catch(() => {});
  }, []);

  const handleSetupEvent = (ev: SetupEvent) => {
    if (ev.event === "stage") {
      setStageText(ev.data.name);
      setPercent(null);
    } else if (ev.event === "download") {
      setStageText(`Downloading ${ev.data.name}`);
      setPercent(ev.data.percent);
    } else if (ev.event === "log") {
      setLogs((prev) => [...prev.slice(-40), ev.data.line]);
    } else if (ev.event === "done") {
      setStageText(ev.data.name);
      setPercent(100);
    } else if (ev.event === "error") {
      setTaskError(ev.data.message);
    }
  };

  const runInstallRuntime = async () => {
    if (!gpuOk || busyTask) return;
    setBusyTask("runtime");
    setTaskError(null);
    setLogs([]);
    setStageText("Starting Python runtime setup...");
    setPercent(null);
    try {
      await api.installPythonRuntime(handleSetupEvent);
      await onRefreshSetup();
    } catch (err) {
      setTaskError(String(err));
    } finally {
      setBusyTask(null);
    }
  };

  const runDownloadModels = async () => {
    if (!gpuOk || !setup?.runtimeReady || busyTask) return;
    setBusyTask("models");
    setTaskError(null);
    setLogs([]);
    setStageText("Starting FLARE Large download & conversion...");
    setPercent(null);
    try {
      await api.downloadFlareModels(handleSetupEvent);
      await onRefreshSetup();
    } catch (err) {
      setTaskError(String(err));
    } finally {
      setBusyTask(null);
    }
  };

  const runRemoveAll = async () => {
    if (busyTask) return;
    setBusyTask("remove");
    setConfirmRemove(false);
    setTaskError(null);
    setLogs([]);
    setStageText("Removing downloaded Python runtime and FLARE models...");
    setPercent(null);
    try {
      await api.removeRuntimeAndModels();
      await onRefreshSetup();
      setStageText("Downloaded runtime and models removed.");
    } catch (err) {
      setTaskError(String(err));
    } finally {
      setBusyTask(null);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <div>
        <h1 className="text-xl font-semibold text-white">Settings</h1>
        <p className="mt-1 text-sm text-zinc-400">
          Download the local CUDA Python environment and FLARE Large model once, then dictate silently offline.
        </p>
      </div>

      {/* GPU Check Card */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            {gpuOk ? (
              <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
            ) : (
              <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
            )}
            <div>
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-zinc-400" />
                <h2 className="text-sm font-medium text-white">GPU Requirement (8 GB VRAM NVIDIA)</h2>
              </div>
              <p className={`mt-1 text-xs ${gpuOk ? "text-emerald-300" : "text-rose-300"}`}>
                {gpu?.message ?? "Checking NVIDIA GPU..."}
              </p>
              {gpu?.driverVersion && (
                <p className="mt-0.5 text-[11px] text-zinc-500">
                  Driver {gpu.driverVersion} · {gpu.vramMib} MiB detected
                </p>
              )}
            </div>
          </div>
          <button
            onClick={onRefreshGpu}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Re-check
          </button>
        </div>
        {!gpuOk && gpu && (
          <div className="mt-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            The current version won&apos;t work without an NVIDIA GPU with at least 8 GB VRAM. Downloads are disabled on this machine.
          </div>
        )}
      </section>

      {/* Setup Step 1: Python Runtime + PyTorch CUDA */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-medium text-white">
              1. Python Runtime &amp; PyTorch (CUDA 12.4)
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Downloads standalone <code>uv</code>, Python 3.12, CUDA PyTorch, and slim dependencies (no OpenCV or MediaPipe needed in Python).
            </p>
          </div>
          <button
            disabled={!gpuOk || busyTask !== null}
            onClick={runInstallRuntime}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {busyTask === "runtime" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : setup?.runtimeReady ? (
              <CheckCircle2 className="h-3.5 w-3.5" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            {setup?.runtimeReady ? "Reinstall Runtime" : "Download Runtime"}
          </button>
        </div>
        <div className="flex items-center justify-between text-[11px] text-zinc-500">
          <span className="truncate">{setup?.runtimeDir ?? "..."}</span>
          <span className={setup?.runtimeReady ? "text-emerald-400" : "text-amber-400"}>
            {setup?.runtimeReady ? "Installed" : "Not installed"}
          </span>
        </div>
      </section>

      {/* Setup Step 2: FLARE Large Model */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-3">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 className="flex items-center gap-1.5 text-sm font-medium text-white">
              <Sparkles className="h-4 w-4 text-indigo-400" />
              2. FLARE Large Lip-Reading Model
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Downloads the pinned MIT <code>exp_22_2_large/finetuned</code> checkpoint (4.51 GB), converts it to FP16 safetensors, deletes the temp checkpoint, and fetches punctuation + <code>landmarks.task</code>.
            </p>
          </div>
          <button
            disabled={!gpuOk || !setup?.runtimeReady || busyTask !== null}
            onClick={runDownloadModels}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {busyTask === "models" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : setup?.modelsReady ? (
              <CheckCircle2 className="h-3.5 w-3.5" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            {setup?.modelsReady ? "Verify / Redownload" : "Download FLARE"}
          </button>
        </div>
        <div className="flex items-center justify-between text-[11px] text-zinc-500">
          <span className="truncate">{setup?.modelsDir ?? "..."}</span>
          <span className={setup?.modelsReady ? "text-emerald-400" : "text-amber-400"}>
            {setup?.modelsReady
              ? "Ready"
              : `${setup?.missingModels.length ?? 0} files missing`}
          </span>
        </div>
      </section>

      {/* Progress & Logs */}
      {(busyTask || taskError || stageText) && (
        <section className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 space-y-2.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-zinc-200">{stageText}</span>
            {percent !== null && <span className="text-zinc-400">{percent}%</span>}
          </div>
          {percent !== null && (
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full bg-indigo-500 transition-all duration-150"
                style={{ width: `${percent}%` }}
              />
            </div>
          )}
          {taskError && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {taskError}
            </div>
          )}
          {logs.length > 0 && (
            <pre className="max-h-40 overflow-auto rounded-lg bg-zinc-900 p-2.5 font-mono text-[11px] leading-relaxed text-zinc-400">
              {logs.join("\n")}
            </pre>
          )}
        </section>
      )}

      {/* Dictation Controls */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 space-y-4">
        <h2 className="text-sm font-medium text-white">Dictation Controls</h2>

        <div className="grid gap-4 sm:grid-cols-2">
          <label className="space-y-1.5 text-xs">
            <span className="text-zinc-400">Trigger Key (hold or double-tap)</span>
            <select
              value={settings.hotkey}
              onChange={(e) =>
                onSaveSettings({
                  ...settings,
                  hotkey: e.target.value as AppSettings["hotkey"],
                })
              }
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-white"
            >
              <option value="right_ctrl">Right Ctrl (Recommended)</option>
              <option value="right_alt">Right Alt (AltGr warning on non-US)</option>
              <option value="f9">F9</option>
            </select>
          </label>

          <label className="space-y-1.5 text-xs">
            <span className="text-zinc-400">Camera</span>
            <select
              value={settings.cameraId}
              onChange={(e) => onSaveSettings({ ...settings, cameraId: e.target.value })}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-white"
            >
              <option value="">Default webcam</option>
              {cameras.map((cam, idx) => (
                <option key={cam.deviceId} value={cam.deviceId}>
                  {cam.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="flex flex-wrap gap-6 pt-1 text-xs text-zinc-300">
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={settings.autoPaste}
              onChange={(e) => onSaveSettings({ ...settings, autoPaste: e.target.checked })}
              className="accent-indigo-500"
            />
            Auto-paste via Ctrl+V
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={settings.usePunctuation}
              onChange={(e) =>
                onSaveSettings({ ...settings, usePunctuation: e.target.checked })
              }
              className="accent-indigo-500"
            />
            Automatic punctuation &amp; casing
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={settings.showOverlay}
              onChange={(e) => onSaveSettings({ ...settings, showOverlay: e.target.checked })}
              className="accent-indigo-500"
            />
            Show floating caption pill
          </label>
        </div>
      </section>

      {/* Storage Cleanup */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-medium text-white">Local Storage</h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Delete the downloaded Python CUDA runtime and FLARE models from AppData to free disk space. Your settings are kept.
            </p>
          </div>
          {confirmRemove ? (
            <div className="flex shrink-0 items-center gap-2">
              <button
                disabled={busyTask !== null}
                onClick={runRemoveAll}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-2 text-xs font-medium text-white hover:bg-rose-500 disabled:opacity-45"
              >
                {busyTask === "remove" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5" />
                )}
                Confirm Delete
              </button>
              <button
                onClick={() => setConfirmRemove(false)}
                className="rounded-lg border border-zinc-700 px-2.5 py-2 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              disabled={busyTask !== null || (!setup?.runtimeReady && !setup?.modelsReady && !setup?.uvInstalled)}
              onClick={() => setConfirmRemove(true)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-rose-500/40 px-3 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/10 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete Runtime &amp; Models
            </button>
          )}
        </div>
      </section>
    </div>
  );
}
