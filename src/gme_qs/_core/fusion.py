"""Branchwise null normalization and fusion for GME-QS."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from . import methodology as core


def make_fusion(
    scenario: Any,
    methods: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    names: Sequence[str],
    seed: int,
    Mnorm: int = 300,
    weights: Mapping[str, float] | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, float]]:
    """Normalize selected branches by robust null quantiles and take their max."""
    branch_weights = (
        {name: 1.0 for name in names}
        if weights is None
        else {name: float(weights[name]) for name in names}
    )
    normalizers: dict[str, float] = {}
    for branch_index, name in enumerate(names):
        quantiles = []
        for grid_index, jammer_to_noise in enumerate(core.JNR_GRID):
            null_samples = scenario.Sinv @ core.cuts_cached(
                scenario,
                Mnorm,
                H1=False,
                JNR_dB=jammer_to_noise,
                seed=(seed + 700000 + branch_index * 1009 + grid_index * 997),
            )
            quantiles.append(float(np.quantile(methods[name](null_samples), 0.99)))
        normalizers[name] = max(max(quantiles), 1e-12)

    def fused_statistic(samples: np.ndarray) -> np.ndarray:
        normalized = np.vstack(
            [
                branch_weights[name] * methods[name](samples) / normalizers[name]
                for name in names
            ]
        )
        return np.max(normalized, axis=0)

    return fused_statistic, normalizers
