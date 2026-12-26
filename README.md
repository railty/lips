# Speechless (Windows / Tauri)

Camera-only silent dictation for Windows powered by **FLARE** visual speech recognition, MediaPipe face landmarking, and **Tauri 2**.

Inspired by [andytyler/speechless](https://github.com/andytyler/speechless), rewritten as a native Tauri + React + Rust desktop app with an automatic CUDA Python sidecar setup.

> **Status:** Tested on Windows.

## Features

- **Silent lip-reading dictation** — webcam-only input, no microphone required.
- **Global push-to-talk hotkey** — defaults to `Right Ctrl` (configurable in Settings).
- **Floating overlay & auto-paste** — live status overlay while dictating, with automatic pasting into the focused window.
- **Live playground & camera preview** — test lip tracking and transcription directly in the app.
- **Automatic punctuation** — optional ONNX punctuation restoration.
- **One-click runtime & model setup** — downloads `uv`, creates an isolated Python virtual environment with PyTorch CUDA (`cu124`), and fetches the FLARE and MediaPipe model files into `%APPDATA%`.
- **CUDA GPU detection** — verifies NVIDIA GPU availability and VRAM via `nvidia-smi` before inference.

## Requirements

- **OS:** Windows (tested on Windows 10/11, x64)
- **GPU:** **NVIDIA CUDA GPU with at least 8 GB VRAM** (for CUDA FP16 inference)
- **Webcam:** Any standard USB or integrated camera
- **Drivers:** Up-to-date NVIDIA driver with `nvidia-smi` available

## Architecture

- **Frontend (`src/`):** React 19, TypeScript, Vite, Tailwind CSS v4, Zustand, `@mediapipe/tasks-vision`
- **Desktop shell (`src-tauri/`):** Tauri 2 (Rust), global hotkey hook, Win32 auto-paste, system tray, overlay window, GPU check, and dependency bootstrapper (`uv` + PyTorch CUDA)
- **Inference engine (`engine/`):** Python FLARE encoder/decoder (PyTorch CUDA FP16), beam decoder, and ONNX punctuation model

## Development

### Prerequisites

- Node.js + [pnpm](https://pnpm.io/)
- [Rust](https://www.rust-lang.org/tools/install) (with MSVC build tools)
- Tauri v2 Windows prerequisites (WebView2, C++ Build Tools)

### Commands

```bash
# Install frontend dependencies
pnpm install

# Run in development mode
pnpm tauri:dev

# Build production installer/bundle
pnpm tauri:build
```

On first launch, the app checks for an 8 GB+ NVIDIA GPU and offers to download the Python CUDA runtime and FLARE model weights automatically.

## Credits & Licenses

- Inspired by [andytyler/speechless](https://github.com/andytyler/speechless) — see [`LICENSE.speechless`](LICENSE.speechless).
- FLARE, ConvNeXt, Transformers, and Ghostwriter license notices are preserved under [`engine/`](engine/).
