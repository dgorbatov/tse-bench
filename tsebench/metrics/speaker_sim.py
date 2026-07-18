"""Speaker-similarity metric — cosine between the estimate's speaker embedding
and the enrollment's. Catches speaker confusion (wrong speaker extracted) that
SI-SDR alone can miss on TSE.

Uses SpeechBrain's ECAPA-TDNN (spkrec-ecapa-voxceleb). Lazily loaded and cached;
only available in the scoring image. Returns None if speechbrain isn't installed.
"""
from __future__ import annotations

import numpy as np

_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        from speechbrain.inference.speaker import EncoderClassifier

        _MODEL = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )
    return _MODEL


def _embed(wav: np.ndarray, sr: int) -> np.ndarray | None:
    import torch

    # ECAPA expects 16k mono.
    if sr != 16000:
        import librosa

        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=16000)
    model = _load()
    with torch.no_grad():
        emb = model.encode_batch(torch.tensor(wav).float().unsqueeze(0))
    return emb.squeeze().cpu().numpy()


def ecapa_cosine(est: np.ndarray, enrollment: np.ndarray, sr: int) -> float | None:
    """Cosine similarity of ECAPA embeddings of the estimate vs the enrollment."""
    try:
        a = _embed(est, sr)
        b = _embed(enrollment, sr)
    except Exception:
        return None
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
