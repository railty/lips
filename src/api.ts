import { Channel, invoke } from "@tauri-apps/api/core";
import type {
  AppSettings,
  EngineStatus,
  GpuInfo,
  SetupEvent,
  SetupStatus,
} from "./types";

export const api = {
  checkGpu: () => invoke<GpuInfo>("check_gpu"),
  getSetupStatus: () => invoke<SetupStatus>("get_setup_status"),
  installPythonRuntime: (onEvent: (ev: SetupEvent) => void) => {
    const channel = new Channel<SetupEvent>();
    channel.onmessage = onEvent;
    return invoke<SetupStatus>("install_python_runtime", { onEvent: channel });
  },
  downloadFlareModels: (onEvent: (ev: SetupEvent) => void) => {
    const channel = new Channel<SetupEvent>();
    channel.onmessage = onEvent;
    return invoke<SetupStatus>("download_flare_models", { onEvent: channel });
  },
  removeRuntimeAndModels: () => invoke<SetupStatus>("remove_runtime_and_models"),
  getSettings: () => invoke<AppSettings>("get_settings"),
  saveSettings: (newSettings: AppSettings) =>
    invoke<AppSettings>("save_settings", { newSettings }),
  startEngine: () => invoke<EngineStatus>("start_engine"),
  stopEngine: () => invoke<EngineStatus>("stop_engine"),
  getEngineStatus: () => invoke<EngineStatus>("get_engine_status"),
  pushCrop: (ptsUs: number, energy: number, crops: Uint8Array) =>
    invoke<void>("engine_push_crop", {
      ptsUs: Math.round(ptsUs),
      energy,
      crops: Array.from(crops),
    }),
  endPhrase: (quick: boolean, autoPaste: boolean) =>
    invoke<void>("engine_end_phrase", { quick, autoPaste }),
  resetEngine: () => invoke<void>("engine_reset"),
  formatText: (id: number, text: string) =>
    invoke<void>("engine_format_text", { id, text }),
  copyOrPasteText: (text: string, paste: boolean) =>
    invoke<string>("copy_or_paste_text", { text, paste }),
  setOverlayVisible: (visible: boolean) =>
    invoke<void>("set_overlay_visible", { visible }),
};
