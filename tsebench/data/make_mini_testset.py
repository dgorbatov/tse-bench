"""Generate a small Libri2Mix-STYLE test set from LibriSpeech test-clean.

This is a self-generated slice for fast end-to-end validation and a first live
leaderboard — NOT the official Libri2Mix test set (no WHAM noise, simple gain
mixing). Numbers are directional and clearly labelled as such; the harness also
consumes the official set via prepare_libri2mix.py when you want comparable-to-
paper numbers.

For each mixture: pick two different speakers, sum one utterance each at a chosen
SNR; target = speaker-1's clean source; enrollment = a *different* utterance of
speaker 1. Deterministic given --seed.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from tsebench.data.manifest import ManifestEntry, write_manifest


def _index(root: Path) -> dict[str, list[Path]]:
    by_spk: dict[str, list[Path]] = defaultdict(list)
    for ext in ("*.flac", "*.wav"):
        for p in root.rglob(ext):
            by_spk[p.stem.split("-", 1)[0]].append(p)
    return {k: sorted(v) for k, v in by_spk.items() if len(v) >= 2}


def _load(path: Path, sr: int) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(str(path), sr=sr, mono=True)
    return wav.astype(np.float32)


def _mix_at_snr(target: np.ndarray, interf: np.ndarray, snr_db: float) -> np.ndarray:
    n = min(len(target), len(interf))
    t, i = target[:n], interf[:n]
    pt, pi = np.mean(t**2) + 1e-8, np.mean(i**2) + 1e-8
    scale = np.sqrt(pt / (pi * 10 ** (snr_db / 10)))
    mix = t + scale * i
    peak = np.max(np.abs(mix)) + 1e-8
    return (mix / peak * 0.9).astype(np.float32) if peak > 1 else mix


def build(root: Path, out_dir: Path, n_mix: int, sr: int, snr_db: float, seed: int):
    rng = random.Random(seed)
    by_spk = _index(root)
    speakers = sorted(by_spk)
    if len(speakers) < 2:
        raise SystemExit(f"need >=2 speakers under {root}, found {len(speakers)}")

    (out_dir / "mix").mkdir(parents=True, exist_ok=True)
    (out_dir / "s1").mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    entries = []
    for i in range(n_mix):
        s_tgt, s_int = rng.sample(speakers, 2)
        tgt_utt, enr_utt = rng.sample(by_spk[s_tgt], 2)
        int_utt = rng.choice(by_spk[s_int])

        target = _load(tgt_utt, sr)
        interf = _load(int_utt, sr)
        n = min(len(target), len(interf))
        target = target[:n]
        mix = _mix_at_snr(target, interf, snr_db)

        uid = f"mini_{i:04d}_{tgt_utt.stem}"
        mix_p = (out_dir / "mix" / f"{uid}.wav").resolve()
        s1_p = (out_dir / "s1" / f"{uid}.wav").resolve()
        sf.write(mix_p, mix, sr)
        sf.write(s1_p, target, sr)
        entries.append(ManifestEntry(
            utt_id=uid, mixture=str(mix_p), enrollment=str(enr_utt.resolve()),
            target=str(s1_p), speaker=s_tgt, sr=sr))
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--librispeech-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--n-mix", type=int, default=100)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--snr-db", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    entries = build(args.librispeech_root, args.out_dir, args.n_mix, args.sr,
                    args.snr_db, args.seed)
    n = write_manifest(entries, args.manifest)
    print(f"[mini] generated {n} mixtures -> {args.out_dir}; manifest -> {args.manifest}")


if __name__ == "__main__":
    main()
