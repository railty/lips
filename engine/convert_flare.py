#!/usr/bin/env python3
"""Download, verify, and convert Speechless FLARE Large into FP16 safetensors.

Emits newline-delimited JSON progress events on stdout so the Tauri backend
can drive a smooth progress bar in Settings.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import urllib.request
from zipfile import ZipFile

REV = "4274a85d71186eda7ac425e13e0de27596b3265a"
REPO = "https://huggingface.co/Anony94/FLARE-checkpoints"
PATH = "exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt"
CHECKPOINT = f"{REPO}/resolve/{REV}/{PATH}"
SHA256 = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"
SIZE = 4_847_720_701

PUNCT = "https://huggingface.co/1-800-BAD-CODE/punctuation_fullstop_truecase_english/resolve/b26fd1c40e88678859048898218ea4edcc24c84a/"
SUPPORT = {
    "landmarks.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "english.model": PUNCT + "spe_32k_lc_en.model",
    "english.onnx": PUNCT + "punct_cap_seg_en.onnx",
}

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def emit(event: str, **fields) -> None:
    print(json.dumps(dict(event=event, **fields)), flush=True)


class Metadata:
    """Inert placeholder for training-only dictionary/tokenizer metadata."""

    def __setstate__(self, state):
        self.fields = state


@dataclass(frozen=True)
class Tensor:
    storage: tuple
    offset: int
    shape: tuple
    stride: tuple


def describe(storage, offset, shape, stride, *_):
    return Tensor(storage, offset, shape, stride)


def latin1(value, encoding):
    if encoding != "latin1":
        raise ValueError("Unexpected encoding")
    return value.encode("latin1")


class Index(pickle.Unpickler):
    """Read only a pinned checkpoint's tensor index without executing training code."""

    symbols = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): describe,
        ("torch", "FloatStorage"): "<f4",
        ("torch", "DoubleStorage"): "<f8",
        ("fairseq.data.dictionary", "Dictionary"): Metadata,
        ("fairseq.data.encoders.sentencepiece_bpe", "SentencepieceBPE"): Metadata,
        ("sentencepiece", "SentencePieceProcessor"): Metadata,
        ("_codecs", "encode"): latin1,
    }

    def find_class(self, module, name):
        if (module, name) not in self.symbols:
            raise pickle.UnpicklingError(f"Unexpected checkpoint metadata type: {module}.{name}")
        return self.symbols[module, name]

    def persistent_load(self, entry):
        tag, dtype, key, _, count = entry
        if tag != "storage" or dtype not in ("<f4", "<f8") or not key.isdecimal():
            raise ValueError("Unexpected storage reference")
        return dtype, key, count


def digest(stream) -> str:
    h = sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def fingerprint(path: Path) -> str:
    with path.open("rb") as f:
        return digest(f)


def load_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in (HERE / "flare.sha256").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split()
        pins[name] = expected
    return pins


def download_file(url: str, dest: Path, label: str, expected_size: int | None = None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "speechless-win/0.1"})
    last_pct = -1
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        done = 0
        with dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = min(100, int(done * 100 / total))
                    if pct != last_pct:
                        last_pct = pct
                        emit("download", name=label, percent=pct, bytes=done, total=total)
    emit("download", name=label, percent=100, bytes=done, total=total or done)


def export_weights(archive: ZipFile, entries: dict, output: Path, label: str) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    tensors = {}
    count = len(entries)
    for idx, (name, value) in enumerate(entries.items(), start=1):
        dtype, key, n = value.storage
        strides = tuple(math.prod(value.shape[i + 1 :]) for i in range(len(value.shape)))
        if (
            value.offset != 0
            or dtype != "<f4"
            or math.prod(value.shape) != n
            or strides != value.stride
        ):
            raise ValueError(f"Unexpected tensor layout for {name}")
        raw = archive.read("archive/data/" + key)
        arr = np.frombuffer(raw, dtype=dtype).reshape(value.shape).astype("<f2")
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid values in {name}")
        tensors[name] = arr
        if idx % 40 == 0 or idx == count:
            emit("convert", name=label, percent=int(idx * 100 / count))
    save_file(tensors, str(output))


def convert(source_path: Path, output_dir: Path) -> None:
    from flare.encoder import encoder_state_from_checkpoint
    from flare.small_decoder import decoder_state_from_checkpoint, load_symbols

    emit("stage", name="Verifying FLARE checkpoint SHA-256...")
    with source_path.open("rb") as file:
        file_size = file.seek(0, 2)
        file.seek(0)
        if file_size != SIZE or digest(file) != SHA256:
            raise ValueError(f"SHA-256 mismatch for FLARE checkpoint ({CHECKPOINT})")
        file.seek(0)
        with ZipFile(file) as archive:
            index = Index(BytesIO(archive.read("archive/data.pkl"))).load()
            symbols = index["task_state"]["target_dictionary"].fields["symbols"]
            if symbols != load_symbols(HERE / "flare/dict.wrd.txt"):
                raise ValueError("Decoder vocabulary mismatch")
            state = index["model"]
            enc = encoder_state_from_checkpoint(state)
            dec = decoder_state_from_checkpoint(state)
            if (len(enc), len(dec)) != (636, 159):
                raise ValueError(f"Unexpected FLARE architecture: {(len(enc), len(dec))}")
            emit("stage", name="Converting encoder weights to FP16...")
            export_weights(archive, enc, output_dir / "encoder.safetensors", "encoder.safetensors")
            emit("stage", name="Converting decoder weights to FP16...")
            export_weights(archive, dec, output_dir / "decoder.safetensors", "decoder.safetensors")

    ref = [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]]
    manifest = {
        "name": "flare-large-mit",
        "decoder": "small",
        "licence": "MIT",
        "source": CHECKPOINT,
        "source_sha256": SHA256,
        "dtype": "float16",
        "preprocess": {
            "fps": 25,
            "size": 96,
            "reference_canvas": 256,
            "smoothing_window": 12,
            "lip_reference": ref,
            "face_reference": ref,
            "face_canvas": 256,
            "input_crop": 88,
            "image_mean": 0.421,
            "image_std": 0.165,
            "gray": True,
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    license_bytes = (HERE / "flare/LICENSE.FLARE").read_bytes().replace(b"\r\n", b"\n")
    (output_dir / "LICENSE").write_bytes(license_bytes)


def verify(folder: Path, pins: dict[str, str]) -> bool:
    for name, expected in pins.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or fingerprint(path) != expected:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Output assets directory")
    ap.add_argument("--source", type=Path, help="Optional pre-downloaded checkpoint_last.pt")
    ap.add_argument("--keep-source", action="store_true", help="Do not delete downloaded checkpoint")
    ap.add_argument("--verify", action="store_true", help="Verify existing assets only")
    args = ap.parse_args()

    pins = load_pins()
    if args.verify:
        ok = verify(args.out, pins)
        emit("verified", ok=ok)
        sys.exit(0 if ok else 1)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp)
        need_reader = not all(
            (args.out / f).is_file() and fingerprint(args.out / f) == pins[f]
            for f in ("encoder.safetensors", "decoder.safetensors", "manifest.json", "LICENSE")
        )
        if need_reader:
            source = args.source
            downloaded = False
            if not source:
                source = temp / "checkpoint_last.pt"
                emit("stage", name="Downloading FLARE Large checkpoint (4.51 GB)...")
                download_file(CHECKPOINT, source, "checkpoint_last.pt", expected_size=SIZE)
                downloaded = True
            convert(source, args.out)
            if downloaded and not args.keep_source and source.exists():
                source.unlink(missing_ok=True)

        for name, url in SUPPORT.items():
            dest = args.out / name
            if dest.is_file() and fingerprint(dest) == pins[name]:
                continue
            emit("stage", name=f"Downloading {name}...")
            staged = temp / name
            download_file(url, staged, name)
            if fingerprint(staged) != pins[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            shutil.move(str(staged), str(dest))

    emit("stage", name="Final SHA-256 verification...")
    if not verify(args.out, pins):
        raise ValueError("One or more assets failed final verification")
    emit("done", out=str(args.out))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("error", message=str(exc))
        sys.exit(1)
