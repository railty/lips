"""Live silent dictation engine for Windows (CUDA + Option A frontend crops).

Binary stdin protocol (all multi-byte integers are big-endian):
  0x10 + u64(pts_us) + f32(energy) + u8[96*96](lip) + u8[96*96](face)
      Push one pre-aligned grayscale crop pair from the frontend MediaPipe tracker.
  0x00
      End current phrase (queues beam=10 final refinement).
  0x01
      Reset session and clear queued work.
  0x04
      Quick finish (synchronous beam=4 decode before emitting boundary).
  0x06 + u32(len) + utf8_json({"id": int, "text": str})
      Format a caption or completed dictation with the optional ONNX punctuator.
  0x07
      Unload the optional punctuation model to free memory.
  0x08
      Warm the optional punctuation model.
  0x09
      Health ping (emits {"event": "pong"}).

Each line on stdout is a JSON event. All video and inference buffers stay in RAM.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
import torch

import flare
from fast_beam import decode
from flare.small_decoder import detokenise
from punctuation import PunctuationWorker

clock = time.monotonic
output = threading.RLock()

CROP_SIZE = 96
CROP_BYTES = CROP_SIZE * CROP_SIZE  # 9,216 bytes
FRAME_PAYLOAD_BYTES = 8 + 4 + CROP_BYTES * 2  # 18,444 bytes

CMD_END_PHRASE = 0x00
CMD_RESET = 0x01
CMD_QUICK_FINISH = 0x04
CMD_FORMAT = 0x06
CMD_PUNCT_UNLOAD = 0x07
CMD_PUNCT_WARM = 0x08
CMD_PING = 0x09
CMD_RAW_CROP = 0x10

PREVIEW_SECONDS = 0.76
MIN_MOTION_SECONDS = 0.18
MAX_FRAMES = 490  # ~19.6s at 25 fps

MODEL_DIR = Path(os.getenv("SPEECHLESS_ASSETS", Path(__file__).resolve().parent / "assets"))


def emit(event: str, **fields) -> None:
    with output:
        print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def report_error(stage: str) -> None:
    exc = sys.exc_info()[1]
    name = type(exc).__name__ if exc is not None else "UnknownError"
    print(f"Speechless {stage}: {name}", file=sys.stderr, flush=True)


def launch(fn) -> None:
    threading.Thread(target=fn, daemon=True).start()


def frames25(frames):
    """Resample variable-FPS capture times onto a strict 25 fps timeline."""
    ts = np.array([f[0] for f in frames], dtype=np.float64)
    if len(ts) == 1:
        return np.stack([frames[0][1]])
    midpoints = (ts[1:] + ts[:-1]) * 0.5
    grid = np.arange(ts[0], ts[-1] + 0.02, 0.04)
    idx = np.searchsorted(midpoints, grid)
    idx = np.clip(idx, 0, len(frames) - 1)
    return np.stack([frames[j][1] for j in idx[:MAX_FRAMES]])


def read_exact(stream, size: int) -> bytes | None:
    """Read exactly `size` bytes from binary stdin, or return None on EOF."""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class Engine:
    def __init__(self) -> None:
        manifest_path = MODEL_DIR / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"FLARE manifest not found at {manifest_path}")

        self.pending: set[int] = set()
        self.text = ""
        self.live_id: int | None = None
        self.previews: Queue = Queue(maxsize=1)
        self.phrases: Queue = Queue(maxsize=3)
        self.encoding = threading.Lock()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = None
        self.vram_mib = 0
        if self.device == "cuda":
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = props.name
            self.vram_mib = int(props.total_memory // (1024 * 1024))
            torch.backends.cudnn.benchmark = True
        else:
            emit(
                "warning",
                message="CUDA is unavailable in PyTorch. Falling back to CPU (will be slow).",
            )

        self.model = flare.load(MODEL_DIR, device=self.device)

        # Warm up encoder & decoder kernels once before emitting "ready".
        warm = np.zeros((25, 2, CROP_SIZE, CROP_SIZE), dtype=np.uint8)
        enc = self.encode(warm, lambda: False)
        self.decode(enc, lambda: False, beam=1)

        launch(self.preview_worker)
        launch(self.final_worker)

    @torch.inference_mode()
    def encode(self, batch: np.ndarray, cancelled):
        with self.encoding:
            if cancelled():
                return None
            enc = self.model.encode(batch[:, 0], batch[:, 1])
            if not torch.isfinite(enc).all():
                raise ArithmeticError("Invalid visual encoding")
            return enc.cpu()

    @torch.inference_mode()
    def decode(self, enc, cancelled, beam: int) -> str:
        if enc is None or cancelled():
            return ""
        try:
            return decode(self.model, enc, cancelled, beam=beam)
        except Exception:
            if cancelled():
                return ""
            report_error("incremental decode")
            enc_dev = enc.to(device=self.model.device, dtype=self.model.dtype)
            ids = self.model.decoder.beam_search(
                enc_dev, beam=beam, max_len=min(110, enc.shape[1] // 3 + 8)
            )
            return detokenise(ids, self.model.symbols)

    def preview_worker(self) -> None:
        while True:
            key, frames = self.previews.get()

            def cancelled() -> bool:
                return key != self.live_id or bool(self.pending)

            if cancelled():
                continue
            try:
                enc = self.encode(frames25(frames), cancelled)
                text = self.decode(enc, cancelled, beam=4)
                with output:
                    if not cancelled() and text and text != self.text:
                        self.text = text
                        emit("partial", id=key, text=text, model="FLARE")
            except Exception:
                report_error("preview")

    def preview(self, key: int, frames) -> None:
        try:
            self.previews.get_nowait()
        except Empty:
            pass
        try:
            self.previews.put_nowait((key, frames))
        except Full:
            pass

    def finish(self, key: int, frames, weak: bool = False, quick_final: bool = False) -> None:
        with output:
            self.live_id = None
            self.pending.add(key)
            draft, self.text = self.text, ""
            emit("pending", id=key, text=draft, model="FLARE")
            if weak or len(frames) < 5 or (frames[-1][0] - frames[0][0]) < 0.28:
                self.complete(key, "")
                return
            if not quick_final:
                try:
                    self.phrases.put_nowait((key, frames, draft))
                except Full:
                    self.complete(key, draft)
                return

        def cancelled() -> bool:
            return key not in self.pending

        try:
            enc = self.encode(frames25(frames), cancelled)
            text = self.decode(enc, cancelled, beam=4)
        except Exception:
            report_error("quick finish")
            text = ""
        self.complete(key, text or draft)

    def complete(self, key: int, text: str) -> None:
        with output:
            if key in self.pending:
                self.pending.remove(key)
                emit("final", id=key, text=text, model="FLARE")

    def reset(self) -> None:
        with output:
            self.live_id = None
            self.text = ""
            self.pending.clear()
            for q in (self.previews, self.phrases):
                while not q.empty():
                    try:
                        q.get_nowait()
                    except Empty:
                        break

    def final_worker(self) -> None:
        while True:
            key, frames, fallback = self.phrases.get()

            def cancelled() -> bool:
                return key not in self.pending

            if cancelled():
                continue
            try:
                enc = self.encode(frames25(frames), cancelled)
                text = self.decode(enc, cancelled, beam=10)
                self.complete(key, text or fallback)
            except Exception:
                report_error("refinement")
                self.complete(key, fallback)


def main() -> None:
    use_punct = os.getenv("SPEECHLESS_PUNCTUATION", "1") == "1"
    emit("loading", stage="model")
    try:
        engine = Engine()
    except Exception:
        report_error("startup")
        emit("error", message="Failed to load FLARE model. Check Settings to verify assets and CUDA runtime.")
        sys.exit(1)

    punct = PunctuationWorker(emit, folder=MODEL_DIR, warm=use_punct)
    emit(
        "ready",
        device=engine.device,
        gpu=engine.gpu_name,
        vram_mib=engine.vram_mib,
        model=engine.model.name,
    )

    stdin = sys.stdin.buffer
    phrase_id = 0
    frames: deque = deque(maxlen=MAX_FRAMES)
    active = False
    first_pts_us: int | None = None
    last_preview = 0.0
    motion_seconds = 0.0
    last_t = 0.0

    def close_phrase(quick: bool) -> None:
        nonlocal active, first_pts_us, last_preview, motion_seconds, phrase_id
        if not frames:
            emit("boundary", id=phrase_id)
            active = False
            first_pts_us = None
            motion_seconds = 0.0
            return
        captured = list(frames)
        weak = motion_seconds < MIN_MOTION_SECONDS
        engine.finish(phrase_id, captured, weak=weak, quick_final=quick)
        emit("boundary", id=phrase_id)
        phrase_id += 1
        frames.clear()
        active = False
        first_pts_us = None
        last_preview = 0.0
        motion_seconds = 0.0

    try:
        while True:
            header = read_exact(stdin, 1)
            if header is None:
                break
            cmd = header[0]

            if cmd == CMD_RAW_CROP:
                payload = read_exact(stdin, FRAME_PAYLOAD_BYTES)
                if payload is None:
                    break
                pts_us, energy = struct.unpack_from(">Qf", payload, 0)
                if not active:
                    active = True
                    first_pts_us = pts_us
                    last_t = 0.0
                    motion_seconds = 0.0
                    last_preview = 0.0
                    engine.live_id = phrase_id

                t = max(0.0, (pts_us - (first_pts_us or pts_us)) / 1_000_000.0)
                dt = min(0.12, max(0.0, t - last_t)) if frames else 0.04
                last_t = t
                if energy > 0.025:
                    motion_seconds += dt

                offset = 12
                lip = np.frombuffer(payload, dtype=np.uint8, count=CROP_BYTES, offset=offset).reshape(
                    CROP_SIZE, CROP_SIZE
                ).copy()
                face = np.frombuffer(
                    payload, dtype=np.uint8, count=CROP_BYTES, offset=offset + CROP_BYTES
                ).reshape(CROP_SIZE, CROP_SIZE).copy()
                pair = np.stack([lip, face], axis=0)
                frames.append((t, pair))

                if t >= PREVIEW_SECONDS and (t - last_preview) >= 0.45 and len(frames) >= 12:
                    last_preview = t
                    engine.preview(phrase_id, list(frames))

            elif cmd == CMD_END_PHRASE:
                close_phrase(quick=False)

            elif cmd == CMD_QUICK_FINISH:
                close_phrase(quick=True)

            elif cmd == CMD_RESET:
                engine.reset()
                frames.clear()
                active = False
                first_pts_us = None
                last_preview = 0.0
                motion_seconds = 0.0
                phrase_id += 1
                emit("reset", id=phrase_id)

            elif cmd == CMD_FORMAT:
                len_bytes = read_exact(stdin, 4)
                if len_bytes is None:
                    break
                length = struct.unpack(">I", len_bytes)[0]
                if length > 65536:
                    break
                raw = read_exact(stdin, length)
                if raw is None:
                    break
                try:
                    msg = json.loads(raw.decode("utf-8"))
                    punct.request(msg["id"], msg["text"])
                except Exception:
                    report_error("format request")

            elif cmd == CMD_PUNCT_UNLOAD:
                punct.unload()

            elif cmd == CMD_PUNCT_WARM:
                punct.warm()

            elif cmd == CMD_PING:
                emit("pong")

    finally:
        punct.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
