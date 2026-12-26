import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { Settings, Video } from "lucide-react";
import { api } from "./api";
import { PlaygroundView } from "./components/PlaygroundView";
import { SettingsView } from "./components/SettingsView";
import type {
  AppSettings,
  EngineEvent,
  EngineStatus,
  GpuInfo,
  HotkeyEvent,
  SetupStatus,
} from "./types";

const DEFAULT_SETTINGS: AppSettings = {
  hotkey: "right_ctrl",
  cameraId: "",
  autoPaste: true,
  usePunctuation: true,
  showOverlay: true,
};

export function App() {
  const [tab, setTab] = useState<"playground" | "settings">("settings");
  const [gpu, setGpu] = useState<GpuInfo | null>(null);
  const [setup, setSetup] = useState<SetupStatus | null>(null);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [engine, setEngine] = useState<EngineStatus>({
    running: false,
    ready: false,
    device: null,
    gpu: null,
    vramMib: 0,
    lastError: null,
  });
  const [recording, setRecording] = useState(false);
  const [partialText, setPartialText] = useState("");
  const [finalText, setFinalText] = useState("");

  const refreshGpu = useCallback(async () => {
    const info = await api.checkGpu();
    setGpu(info);
  }, []);

  const refreshSetup = useCallback(async () => {
    const status = await api.getSetupStatus();
    setSetup(status);
    if (status.runtimeReady && status.modelsReady) {
      setTab((prev) => (prev === "settings" ? "playground" : prev));
    }
  }, []);

  const saveSettings = useCallback(async (next: AppSettings) => {
    const saved = await api.saveSettings(next);
    setSettings(saved);
  }, []);

  const startEngine = useCallback(async () => {
    const st = await api.startEngine();
    setEngine(st);
  }, []);

  const stopEngine = useCallback(async () => {
    const st = await api.stopEngine();
    setEngine(st);
    setRecording(false);
  }, []);

  useEffect(() => {
    refreshGpu().catch(() => {});
    refreshSetup().catch(() => {});
    api.getSettings().then(setSettings).catch(() => {});
    api.getEngineStatus().then(setEngine).catch(() => {});

    const unlistenEngine = listen<EngineEvent>("engine-event", (e) => {
      const ev = e.payload;
      console.log("[engine-event]", ev);
      if (ev.event === "ready") {
        setEngine({
          running: true,
          ready: true,
          device: ev.device ?? null,
          gpu: ev.gpu ?? null,
          vramMib: ev.vram_mib ?? 0,
          lastError: null,
        });
      } else if (ev.event === "exited") {
        setEngine((prev) => ({ ...prev, running: false, ready: false }));
        setRecording(false);
      } else if (ev.event === "error") {
        setEngine((prev) => ({ ...prev, lastError: ev.message ?? "Engine error" }));
      } else if (ev.event === "partial") {
        setPartialText(ev.text ?? "");
      } else if (ev.event === "final") {
        setPartialText("");
        setFinalText(ev.text ?? "");
        if (ev.text && ev.id !== undefined) {
          api.formatText(ev.id, ev.text).catch(() => {});
        }
      } else if (ev.event === "formatted" && ev.text) {
        setFinalText(ev.text);
      }
    });

    const unlistenHotkey = listen<HotkeyEvent>("hotkey-event", (e) => {
      if (e.payload.action === "start") {
        setRecording(true);
        setPartialText("");
        api.setOverlayVisible(true).catch(() => {});
      } else if (e.payload.action === "stop") {
        setRecording(false);
        api.endPhrase(false, true).catch(() => {});
        setTimeout(() => api.setOverlayVisible(false).catch(() => {}), 900);
      } else if (e.payload.action === "cancel") {
        setRecording(false);
        setPartialText("");
        api.resetEngine().catch(() => {});
        api.setOverlayVisible(false).catch(() => {});
      }
    });

    return () => {
      unlistenEngine.then((f) => f());
      unlistenHotkey.then((f) => f());
    };
  }, [refreshGpu, refreshSetup]);

  const toggleRecord = () => {
    if (recording) {
      setRecording(false);
      api.endPhrase(false, false).catch(() => {});
    } else {
      setPartialText("");
      setRecording(true);
    }
  };

  return (
    <div className="flex h-full w-full bg-[#0b0d12] text-zinc-100">
      {/* Sidebar */}
      <aside className="flex w-52 shrink-0 flex-col border-r border-zinc-800/80 bg-zinc-950/70 p-3">
        <div className="mb-5 px-2 pt-1">
          <div className="text-sm font-semibold tracking-tight text-white">Speechless</div>
          <div className="text-[11px] text-zinc-500">Silent lip dictation</div>
        </div>

        <nav className="space-y-1">
          <button
            onClick={() => setTab("playground")}
            className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium transition ${
              tab === "playground"
                ? "bg-zinc-800 text-white"
                : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
            }`}
          >
            <Video className="h-4 w-4" />
            Playground
          </button>
          <button
            onClick={() => setTab("settings")}
            className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium transition ${
              tab === "settings"
                ? "bg-zinc-800 text-white"
                : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
            }`}
          >
            <Settings className="h-4 w-4" />
            Settings
          </button>
        </nav>

        <div className="mt-auto rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5 text-[11px]">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                engine.ready
                  ? "bg-emerald-400"
                  : engine.running
                    ? "animate-pulse bg-amber-400"
                    : "bg-zinc-600"
              }`}
            />
            <span className="font-medium text-zinc-200">
              {engine.ready ? "Engine Ready" : engine.running ? "Loading Model..." : "Engine Stopped"}
            </span>
          </div>
          {engine.gpu && (
            <div className="mt-1 truncate text-zinc-500">{engine.gpu}</div>
          )}
          {engine.lastError && (
            <div className="mt-1 text-rose-400">{engine.lastError}</div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto">
        {tab === "settings" ? (
          <SettingsView
            gpu={gpu}
            setup={setup}
            settings={settings}
            onRefreshGpu={refreshGpu}
            onRefreshSetup={refreshSetup}
            onSaveSettings={saveSettings}
          />
        ) : (
          <PlaygroundView
            setup={setup}
            settings={settings}
            engine={engine}
            partialText={partialText}
            finalText={finalText}
            recording={recording}
            onToggleRecord={toggleRecord}
            onStartEngine={startEngine}
            onStopEngine={stopEngine}
          />
        )}
      </main>
    </div>
  );
}
