"""Manifest schema — the contract between the inference and scoring stages.

A manifest is a JSONL file; each line is one extraction task:

    {
      "utt_id":    "1089-134686-0000_2_61-70968-0000",  # unique, stable
      "mixture":   "/abs/path/mix.wav",                  # input mixture
      "enrollment":"/abs/path/enroll.wav",               # target-speaker cue
      "target":    "/abs/path/s1.wav",                    # clean reference (for scoring)
      "speaker":   "1089",                                # target speaker id
      "sr":        16000                                  # sample rate of all three
    }

`target` is only needed by the scoring stage (intrusive metrics). The inference
stage reads `mixture` + `enrollment` and writes `outputs/<model>/<utt_id>.wav`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class ManifestEntry:
    utt_id: str
    mixture: str
    enrollment: str
    target: str
    speaker: str
    sr: int

    def __post_init__(self) -> None:
        for field in ("utt_id", "mixture", "enrollment", "speaker"):
            if not getattr(self, field):
                raise ValueError(f"ManifestEntry.{field} must be non-empty")
        if self.sr <= 0:
            raise ValueError(f"ManifestEntry.sr must be positive, got {self.sr}")


def write_manifest(entries: Iterable[ManifestEntry], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for e in entries:
            f.write(json.dumps(asdict(e)) + "\n")
            n += 1
    return n


def read_manifest(path: str | Path) -> Iterator[ManifestEntry]:
    with Path(path).open() as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield ManifestEntry(**json.loads(line))
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: bad manifest entry: {e}") from e
