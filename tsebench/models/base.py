"""The one interface every model implements.

An adapter wraps a pretrained TSE model behind two methods. Keep adapters thin:
load the checkpoint, run one extraction, return the estimated waveform. All I/O,
resampling, batching, and metric computation live outside the adapter.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TSEModel(ABC):
    """Adapter interface for a pretrained target-speaker-extraction model."""

    #: sample rate the model operates at; the runner resamples to/from this.
    native_sr: int = 16000

    @abstractmethod
    def load(self, device: str = "cuda") -> None:
        """Load weights onto `device`. Called once before extraction."""

    @abstractmethod
    def extract(
        self, mixture: np.ndarray, enrollment: np.ndarray, sr: int
    ) -> np.ndarray:
        """Extract the target speaker.

        Args:
            mixture:    1-D float32 waveform of the mixture, at `sr`.
            enrollment: 1-D float32 waveform of the target-speaker cue, at `sr`.
            sr:         sample rate of both inputs (equals `native_sr`; the
                        runner has already resampled).

        Returns:
            1-D float32 estimated target waveform at `sr`.
        """
