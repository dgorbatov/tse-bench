"""Dependency-free passthrough model — returns the mixture unchanged.

Not a real extractor; it exists to validate the runner -> scoring -> dashboard
plumbing on CPU without any heavy model deps. Its SI-SDRi should be ~0 dB by
construction (estimate == mixture), which is a useful sanity check on the metric.
"""
from __future__ import annotations

import numpy as np

from tsebench.models.base import TSEModel
from tsebench.models.registry import register


@register("dummy")
class Dummy(TSEModel):
    native_sr = 16000

    def load(self, device: str = "cpu") -> None:
        pass

    def extract(self, mixture: np.ndarray, enrollment: np.ndarray, sr: int) -> np.ndarray:
        return mixture.astype(np.float32)
