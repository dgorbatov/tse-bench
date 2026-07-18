"""WeSep BSRNN adapter — VoxCeleb-trained audio-only reference TSE.

Model: bsrnn_ecapa_vox1 (ModelScope wenet/wesep_pretrained_models). NOTE this is
trained on VoxCeleb1, NOT Libri2Mix, so on a Libri2Mix test set it is a
*cross-domain* data point — informative, but not comparable to Libri2Mix-trained
numbers. Native sr 16 kHz.

WeSep's Extractor consumes file paths, so we round-trip the arrays through temp
wavs (WeSep also applies Silero-VAD to the enrollment internally). Only imported
inside the WeSep Docker image.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from tsebench.models.base import TSEModel
from tsebench.models.registry import register


@register("wesep_bsrnn")
class WeSepBSRNN(TSEModel):
    native_sr = 16000

    def __init__(self, language: str = "english"):
        self.language = language
        self._model = None

    def load(self, device: str = "cuda") -> None:
        from wesep.cli.extractor import load_model

        self._model = load_model(self.language)
        # Extractor honors .device if present.
        if hasattr(self._model, "set_device"):
            self._model.set_device(device)
        elif hasattr(self._model, "device"):
            self._model.device = device

    def extract(self, mixture: np.ndarray, enrollment: np.ndarray, sr: int) -> np.ndarray:
        assert self._model is not None, "call load() first"
        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            mix_p = Path(td) / "mix.wav"
            enr_p = Path(td) / "enr.wav"
            sf.write(mix_p, mixture.astype(np.float32), sr)
            sf.write(enr_p, enrollment.astype(np.float32), sr)
            est = self._model.extract_speech(str(mix_p), str(enr_p))
        est = np.asarray(getattr(est, "cpu", lambda: est)()).squeeze()
        return est.astype(np.float32)
