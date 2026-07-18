"""Build a TSE manifest from a generated Libri2Mix directory.

Libri2Mix gives you `mix_clean/`, `s1/`, `s2/` wavs but NOT enrollment cues. TSE
needs, for each target speaker in a mixture, a *different* utterance of that
speaker to use as the enrollment. We source enrollment from the original
LibriSpeech audio (the same corpus Libri2Mix is built from), picking a random
utterance of the target speaker that is not one of the two used in the mixture.

Libri2Mix filenames encode the two source utterances, e.g.:
    1089-134686-0000_2830-3980-0001.wav
              ^ s1 utt-id          ^ s2 utt-id
and a LibriSpeech utt-id `1089-134686-0000` maps to
    <librispeech>/*/1089/134686/1089-134686-0000.flac
The speaker id is the first field (`1089`).

Determinism: enrollment is chosen with a per-utterance seed so re-running yields
the same manifest (enrollment choice affects scores, so it must be fixed).
"""
from __future__ import annotations

import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from tsebench.data.manifest import ManifestEntry, write_manifest


def _speaker_of(utt_id: str) -> str:
    return utt_id.split("-", 1)[0]


def _index_librispeech(root: Path) -> dict[str, list[Path]]:
    """speaker id -> list of that speaker's utterance files (flac/wav)."""
    by_spk: dict[str, list[Path]] = defaultdict(list)
    for ext in ("*.flac", "*.wav"):
        for p in root.rglob(ext):
            by_spk[_speaker_of(p.stem)].append(p)
    if not by_spk:
        raise FileNotFoundError(f"no .flac/.wav found under {root}")
    return by_spk


def _pick_enrollment(
    spk: str, exclude: set[str], pool: dict[str, list[Path]], seed_key: str
) -> Path | None:
    cands = [p for p in pool.get(spk, []) if p.stem not in exclude]
    if not cands:
        return None
    seed = int(hashlib.sha1(seed_key.encode()).hexdigest()[:8], 16)
    return random.Random(seed).choice(sorted(cands))


def build(
    libri2mix_root: Path,
    librispeech_root: Path,
    subset: str,
    sr: int,
    both_speakers: bool,
) -> list[ManifestEntry]:
    mix_dir = libri2mix_root / subset / "mix_clean"
    if not mix_dir.is_dir():
        raise FileNotFoundError(f"missing mixtures dir: {mix_dir}")
    ls_index = _index_librispeech(librispeech_root)

    entries: list[ManifestEntry] = []
    skipped = 0
    for mix in sorted(mix_dir.glob("*.wav")):
        src_utts = mix.stem.split("_")  # [s1_utt, s2_utt]
        if len(src_utts) != 2:
            skipped += 1
            continue
        used = set(src_utts)
        targets = [("s1", src_utts[0])] + ([("s2", src_utts[1])] if both_speakers else [])
        for src_name, tgt_utt in targets:
            target_wav = libri2mix_root / subset / src_name / mix.name
            if not target_wav.is_file():
                skipped += 1
                continue
            spk = _speaker_of(tgt_utt)
            enroll = _pick_enrollment(spk, used, ls_index, seed_key=mix.stem + src_name)
            if enroll is None:
                skipped += 1
                continue
            entries.append(
                ManifestEntry(
                    utt_id=f"{mix.stem}__{src_name}",
                    mixture=str(mix.resolve()),
                    enrollment=str(enroll.resolve()),
                    target=str(target_wav.resolve()),
                    speaker=spk,
                    sr=sr,
                )
            )
    if skipped:
        print(f"[prepare_libri2mix] skipped {skipped} entries (missing target/enrollment)")
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--libri2mix-root", type=Path, required=True,
                    help="root containing <subset>/{mix_clean,s1,s2}")
    ap.add_argument("--librispeech-root", type=Path, required=True,
                    help="original LibriSpeech root (source of enrollment cues)")
    ap.add_argument("--subset", default="wav16k/min/test",
                    help="path under libri2mix-root, e.g. wav16k/min/test")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--single-target", action="store_true",
                    help="only extract s1 (default: both s1 and s2)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    entries = build(
        args.libri2mix_root, args.librispeech_root, args.subset, args.sr,
        both_speakers=not args.single_target,
    )
    n = write_manifest(entries, args.out)
    print(f"[prepare_libri2mix] wrote {n} entries -> {args.out}")


if __name__ == "__main__":
    main()
