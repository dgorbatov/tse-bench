"""Inference stage: manifest -> estimated wavs + run record.

Runs inside a model's Docker image. Handles all standardization the adapter must
NOT worry about: load audio, resample to the model's native_sr, run `extract`,
write `<out>/<utt_id>.wav` at native_sr, and record everything needed to
reproduce the run.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from tsebench.data.manifest import read_manifest
from tsebench.models import registry

# model name -> module that registers it (imported lazily so heavy deps only
# load inside that model's image).
_ADAPTER_MODULES = {
    "dummy": "tsebench.models.dummy_adapter",
    "espnet_speakerbeam": "tsebench.models.espnet_speakerbeam_adapter",
    "wesep_bsrnn": "tsebench.models.wesep_adapter",
}


def _load_audio(path: str, sr: int) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def run(model_name: str, manifest: Path, out_dir: Path, device: str, limit: int | None) -> None:
    import soundfile as sf

    if model_name in _ADAPTER_MODULES:
        importlib.import_module(_ADAPTER_MODULES[model_name])
    model = registry.build(model_name)
    model.load(device=device)
    sr = model.native_sr

    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(exist_ok=True)

    t0 = time.time()
    n = 0
    for entry in read_manifest(manifest):
        if limit is not None and n >= limit:
            break
        mix = _load_audio(entry.mixture, sr)
        enr = _load_audio(entry.enrollment, sr)
        est = model.extract(mix, enr, sr)
        sf.write(wav_dir / f"{entry.utt_id}.wav", est, sr)
        n += 1
        if n % 25 == 0:
            print(f"[runner] {model_name}: {n} done", flush=True)

    record = {
        "model": model_name,
        "native_sr": sr,
        "device": device,
        "manifest": str(manifest),
        "n_utterances": n,
        "wall_seconds": round(time.time() - t0, 1),
        "git_sha": _git_sha(),
        "platform": platform.platform(),
    }
    (out_dir / "run_record.json").write_text(json.dumps(record, indent=2))
    print(f"[runner] {model_name}: {n} utterances in {record['wall_seconds']}s -> {wav_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TSE inference for one model.")
    ap.add_argument("--model", required=True, help=f"one of {sorted(_ADAPTER_MODULES)}")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="cap utterances (debug)")
    args = ap.parse_args()
    run(args.model, args.manifest, args.out, args.device, args.limit)


if __name__ == "__main__":
    main()
