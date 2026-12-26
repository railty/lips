export interface GpuInfo {
  available: boolean;
  name: string | null;
  vramMib: number;
  vramGb: number;
  driverVersion: string | null;
  meetsRequirement: boolean;
  minVramGb: number;
  message: string;
}

export interface SetupStatus {
  runtimeDir: string;
  modelsDir: string;
  uvInstalled: boolean;
  pythonInstalled: boolean;
  runtimeReady: boolean;
  modelsReady: boolean;
  missingModels: string[];
  landmarksPath: string | null;
}

export type SetupEvent =
  | { event: "stage"; data: { name: string } }
  | { event: "download"; data: { name: string; percent: number; bytes: number; total: number } }
  | { event: "log"; data: { line: string } }
  | { event: "done"; data: { name: string } }
  | { event: "error"; data: { message: string } };

export interface AppSettings {
  hotkey: "right_ctrl" | "right_alt" | "f9";
  cameraId: string;
  autoPaste: boolean;
  usePunctuation: boolean;
  showOverlay: boolean;
}

export interface EngineStatus {
  running: boolean;
  ready: boolean;
  device: string | null;
  gpu: string | null;
  vramMib: number;
  lastError: string | null;
}

export interface EngineEvent {
  event: string;
  id?: number;
  text?: string;
  device?: string;
  gpu?: string;
  vram_mib?: number;
  message?: string;
  stage?: string;
  model?: string;
}

export interface HotkeyEvent {
  action: "start" | "stop" | "cancel";
  handsFree: boolean;
}
