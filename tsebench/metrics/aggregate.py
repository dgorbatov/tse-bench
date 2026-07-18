"""Scoring stage: estimated wavs + references -> per-utterance + aggregate metrics.

Runs in the shared scoring image. Model-agnostic: reads the manifest (for
targets/enrollment) and each model's `outputs/<model>/wav/*.wav`. Writes, per
model, `outputs/<model>/metrics.json` (per-utt + aggregate), and a combined
`results/leaderboard.{json,csv,md}`.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from tsebench.data.manifest import ManifestEntry, read_manifest
from tsebench.metrics import intrusive, speaker_sim

_METRIC_KEYS = ["si_sdri", "si_sdr", "sdri", "sdr", "pesq", "estoi", "spk_cos"]


def _load(path: str, sr: int) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def _score_utt(entry: ManifestEntry, est_path: Path, do_spk: bool) -> dict | None:
    if not est_path.is_file():
        return None
    sr = entry.sr
    est = _load(str(est_path), sr)
    ref = _load(entry.target, sr)
    mix = _load(entry.mixture, sr)
    row = {"utt_id": entry.utt_id, **intrusive.compute_all(est, ref, mix, sr)}
    if do_spk:
        enr = _load(entry.enrollment, sr)
        row["spk_cos"] = speaker_sim.ecapa_cosine(est, enr, sr)
    return row


def _aggregate(rows: list[dict]) -> dict:
    agg = {}
    for k in _METRIC_KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        agg[k] = round(statistics.fmean(vals), 4) if vals else None
    return agg


def score_model(manifest: Path, model_dir: Path, do_spk: bool) -> dict:
    wav_dir = model_dir / "wav"
    rows = []
    for entry in read_manifest(manifest):
        r = _score_utt(entry, wav_dir / f"{entry.utt_id}.wav", do_spk)
        if r is not None:
            rows.append(r)
    agg = _aggregate(rows)
    result = {"model": model_dir.name, "n_scored": len(rows), "aggregate": agg, "per_utt": rows}
    (model_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def _write_leaderboard(results: list[dict], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    # rank by SI-SDRi desc (None last)
    ranked = sorted(
        results, key=lambda r: (r["aggregate"].get("si_sdri") is None,
                                -(r["aggregate"].get("si_sdri") or 0)))
    board = [{"model": r["model"], "n_scored": r["n_scored"], **r["aggregate"]} for r in ranked]

    (results_dir / "leaderboard.json").write_text(json.dumps(board, indent=2))

    cols = ["model", "n_scored"] + _METRIC_KEYS
    with (results_dir / "leaderboard.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(board)

    lines = ["# TSE-Bench leaderboard", "",
             "Ranked by SI-SDRi (dB). Higher is better for all except where noted.", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in board:
        lines.append("| " + " | ".join(
            "—" if row.get(c) is None else str(row.get(c)) for c in cols) + " |")
    (results_dir / "leaderboard.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score model outputs into a leaderboard.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--no-speaker-sim", action="store_true",
                    help="skip ECAPA speaker cosine (faster / no speechbrain)")
    args = ap.parse_args()

    model_dirs = [d for d in sorted(args.outputs.glob("*")) if (d / "wav").is_dir()]
    if not model_dirs:
        raise SystemExit(f"no model output dirs with wav/ under {args.outputs}")
    results = [score_model(args.manifest, d, do_spk=not args.no_speaker_sim) for d in model_dirs]
    _write_leaderboard(results, args.results)
    for r in results:
        print(f"[score] {r['model']}: n={r['n_scored']} agg={r['aggregate']}")
    print(f"[score] leaderboard -> {args.results}/leaderboard.md")


if __name__ == "__main__":
    main()
