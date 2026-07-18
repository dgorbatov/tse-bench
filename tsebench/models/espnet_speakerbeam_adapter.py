"""ESPnet TD-SpeakerBeam adapter — Libri2Mix-trained, audio-only reference TSE.

Model: espnet/Wangyou_Zhang_librimix_train_enh_tse_td_speakerbeam_raw
Published: SI-SNR 10.74 dB on the LibriMix test set (our Phase-5 sanity anchor).
LibriMix is 8 kHz, so native_sr = 8000.

Only imported inside the ESPnet Docker image (heavy deps).
"""
from __future__ import annotations

import inspect

import numpy as np

from tsebench.models.base import TSEModel
from tsebench.models.registry import register

_DEFAULT_ID = "espnet/Wangyou_Zhang_librimix_train_enh_tse_td_speakerbeam_raw"


@register("espnet_speakerbeam")
class ESPnetSpeakerBeam(TSEModel):
    native_sr = 8000

    def __init__(self, model_id: str = _DEFAULT_ID):
        self.model_id = model_id
        self._sep = None
        self._enroll_kw = "enroll_ref1"

    def load(self, device: str = "cuda") -> None:
        from espnet2.bin.enh_tse_inference import SeparateSpeech

        self._sep = SeparateSpeech.from_pretrained(
            self.model_id, normalize_output_wav=True, device=device
        )
        # ESPnet TSE enroll kwarg has been enroll_ref{n}; confirm against the
        # installed version rather than assuming.
        params = inspect.signature(self._sep.__call__).parameters
        for cand in ("enroll_ref1", "enroll_ref", "enroll"):
            if cand in params:
                self._enroll_kw = cand
                break

    def extract(self, mixture: np.ndarray, enrollment: np.ndarray, sr: int) -> np.ndarray:
        assert self._sep is not None, "call load() first"
        kwargs = {self._enroll_kw: enrollment[None, :].astype(np.float32)}
        out = self._sep(mixture[None, :].astype(np.float32), **kwargs)
        est = out[0]
        return np.asarray(est).squeeze().astype(np.float32)
