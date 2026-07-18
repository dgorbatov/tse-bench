"""Reference-based (intrusive) metrics.

SI-SDR / SDR are implemented in pure numpy so the core metric is dependency-light
and unit-testable anywhere. PESQ and (E)STOI use optional third-party libs and
degrade gracefully to None if not installed.

All functions take 1-D float arrays already aligned to the same length/sr.
Convention: `est` = estimate, `ref` = clean target reference, `mix` = mixture
(needed only for improvement metrics, since SI-SDRi = SI-SDR(est,ref) -
SI-SDR(mix,ref)).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-8


def _align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    return a[:n].astype(np.float64), b[:n].astype(np.float64)


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB (Le Roux et al., 2019)."""
    est, ref = _align(est, ref)
    est = est - est.mean()
    ref = ref - ref.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + _EPS)
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + _EPS) / (np.dot(noise, noise) + _EPS)))


def sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Plain SNR-style SDR in dB (no scale invariance)."""
    est, ref = _align(est, ref)
    noise = est - ref
    return float(10 * np.log10((np.dot(ref, ref) + _EPS) / (np.dot(noise, noise) + _EPS)))


def si_sdri(est: np.ndarray, ref: np.ndarray, mix: np.ndarray) -> float:
    """SI-SDR improvement over the unprocessed mixture."""
    return si_sdr(est, ref) - si_sdr(mix, ref)


def sdri(est: np.ndarray, ref: np.ndarray, mix: np.ndarray) -> float:
    return sdr(est, ref) - sdr(mix, ref)


def pesq_wb(est: np.ndarray, ref: np.ndarray, sr: int) -> float | None:
    """Wideband PESQ (needs 16k). Returns None if lib missing or sr unsupported."""
    try:
        from pesq import pesq as _pesq
    except Exception:
        return None
    if sr not in (8000, 16000):
        return None
    est, ref = _align(est, ref)
    mode = "wb" if sr == 16000 else "nb"
    try:
        return float(_pesq(sr, ref, est, mode))
    except Exception:
        return None


def estoi(est: np.ndarray, ref: np.ndarray, sr: int) -> float | None:
    try:
        from pystoi import stoi as _stoi
    except Exception:
        return None
    est, ref = _align(est, ref)
    try:
        return float(_stoi(ref, est, sr, extended=True))
    except Exception:
        return None


def compute_all(est: np.ndarray, ref: np.ndarray, mix: np.ndarray, sr: int) -> dict:
    """Every intrusive metric for one utterance. Missing libs -> None."""
    return {
        "si_sdr": si_sdr(est, ref),
        "si_sdri": si_sdri(est, ref, mix),
        "sdr": sdr(est, ref),
        "sdri": sdri(est, ref, mix),
        "pesq": pesq_wb(est, ref, sr),
        "estoi": estoi(est, ref, sr),
    }
