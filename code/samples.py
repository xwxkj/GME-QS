"""Independent synthetic primary samples."""

from __future__ import annotations

import numpy as np


def _cholesky_covariance(scenario):
    if not hasattr(scenario, "_gme_qs_cholesky"):
        scenario._gme_qs_cholesky = np.linalg.cholesky(
            scenario.R + 1e-12 * np.eye(scenario.R.shape[0])
        )
    return scenario._gme_qs_cholesky


def cuts_cached(
    scenario,
    sample_count: int,
    *,
    H1: bool = False,
    SNR_dB: float = 18.0,
    JNR_dB: float = 18.0,
    seed: int = 0,
    whitened: bool = False,
):
    """Generate CUT samples with deterministic seeds and cached covariance."""
    rng = np.random.default_rng(seed)
    dimension = scenario.R.shape[0]
    white = (
        rng.standard_normal((dimension, sample_count))
        + 1j * rng.standard_normal((dimension, sample_count))
    ) / np.sqrt(2)
    if whitened:
        if not hasattr(scenario, "_whitened_noise_factor"):
            scenario._whitened_noise_factor = scenario.Sinv @ _cholesky_covariance(scenario)
        noise_factor = scenario._whitened_noise_factor
        nuisance_basis = scenario.Bw_true
        target_basis = scenario.Aw
    else:
        noise_factor = _cholesky_covariance(scenario)
        nuisance_basis = scenario.B_true
        target_basis = scenario.A
    samples = noise_factor @ white

    nuisance_order = scenario.truep.shape[0]
    jammer_to_noise = 10 ** (JNR_dB / 10)
    nuisance_coordinates = (
        rng.standard_normal((nuisance_order, sample_count))
        + 1j * rng.standard_normal((nuisance_order, sample_count))
    ) / np.sqrt(2)
    nuisance_coordinates *= np.sqrt(jammer_to_noise)
    samples = samples + nuisance_basis @ nuisance_coordinates

    if H1:
        signal_to_noise = 10 ** (SNR_dB / 10)
        target_coordinates = (
            rng.standard_normal((1, sample_count))
            + 1j * rng.standard_normal((1, sample_count))
        ) / np.sqrt(2)
        target_coordinates *= np.sqrt(signal_to_noise)
        samples = samples + target_basis @ target_coordinates
    return samples
