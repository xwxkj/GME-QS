"""Numerical core for the Guarded Multi-Extremum Quotient-Subspace detector.

The public detector is constructed from target-free learning data, a prescribed
(or independently estimated) nuisance order, branchwise null normalization,
and two covariance-invariant learning-geometry features.  It does not use the
cell-under-test statistic, experiment sweep labels, or comparison-method
outputs when selecting the final statistic.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import common_domain as fe
from . import simulation as r3
from .published_adapters import cuts_cached as _cuts_cached

PFA = 0.01
SNR_DB = 18.0
JNR_GRID = (10.0, 18.0, 26.0, 30.0)
FORMAL_EXTERNAL = (
    "Kelly/ASD",
    "AMF",
    "ACE",
    "Grid-QS",
    "PCA-NS-QS",
    "PSO-QS",
    "WC-RAB-Kelly",
    "CM-FPBF-AD",
    "PCPT-ISRJ-AD",
)


def orth(matrix: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis for ``matrix``."""
    return r3.orth(matrix)


def projector(matrix: np.ndarray) -> np.ndarray:
    """Return the orthogonal projector onto ``span(matrix)``."""
    basis = orth(matrix)
    if basis.shape[1]:
        return basis @ basis.conj().T
    return np.zeros((matrix.shape[0], matrix.shape[0]), dtype=complex)


def make_qs(
    target_basis: np.ndarray,
    nuisance_basis: np.ndarray | None = None,
    kind: str = "kelly",
    mix: float = 0.04,
) -> Callable[[np.ndarray], np.ndarray]:
    """Construct one fixed-branch quotient-subspace statistic."""
    return fe.make_qs_cached(target_basis, nuisance_basis, kind, mix)


def multi_extremum_search(
    scenario: Any,
    *,
    tau: float = 0.18,
    population_size: int = 6,
    generations: int = 2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the locked multi-basin directional nuisance search."""
    parameters, coarse = r3.me_qpg_search(
        scenario,
        tau=tau,
        P=population_size,
        G=generations,
        seed=seed,
    )
    return np.asarray(parameters), np.asarray(coarse)


def local_single_start(
    scenario: Any,
    *,
    tau: float = 0.18,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-start local-profile counterpart used only in the ablation."""
    del tau  # the deterministic baseline applies its own fixed protection
    estimates = fe.fast_learn(scenario, seed, grid_n_fine=33)
    return np.asarray(estimates["qpg"]), np.asarray(estimates["coarse"])


def grid_only(scenario: Any) -> tuple[np.ndarray, np.ndarray]:
    """Coarse grid-only nuisance estimate used only for diagnostics."""
    nuisance_order = scenario.truep.shape[0]
    parameters = r3.grid_greedy(
        scenario.XLw,
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
        J=nuisance_order,
        grid_n=11,
    )
    parameters = np.asarray(parameters)
    return parameters, parameters


def build_codebook(
    scenario: Any,
    seed: int,
    *,
    search_mode: str = "multi",
    quotient_gate: bool = True,
) -> tuple[dict[str, Callable], dict[str, Any]]:
    """Build the unified guarded nuisance codebook.

    Each candidate follows

    ``B_i = orth([B_par,i, (I - alpha_i P_A) U_r,i, D_i])``,

    where any block may be omitted.  Parametric, residual-augmented,
    target-protected data, bridge, and shifted-perpendicular candidates are
    therefore instances of one common template.
    """
    base_methods, _, estimates = fe.build_methods(scenario, seed, "", "")
    nuisance_order = scenario.truep.shape[0]
    protection = 0.18 if quotient_gate else 0.0

    if search_mode == "multi":
        parameters, coarse = multi_extremum_search(
            scenario,
            tau=protection,
            seed=seed + 37,
        )
    elif search_mode == "single":
        parameters, coarse = local_single_start(
            scenario,
            tau=protection,
            seed=seed + 37,
        )
    elif search_mode == "grid":
        parameters, coarse = grid_only(scenario)
    else:
        raise ValueError(f"Unknown search_mode={search_mode!r}")

    parametric_basis = r3.build_Bw(
        parameters,
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    coarse_basis = r3.build_Bw(
        coarse,
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    residual_basis, _ = r3.residual_augmented_B(
        scenario,
        parametric_basis,
        tau_res=0.15 if quotient_gate else 0.0,
        max_extra=1,
        energy_ratio_thresh=0.48,
    )

    left_vectors, _, _ = np.linalg.svd(scenario.XLw, full_matrices=False)
    principal_basis = left_vectors[:, : max(1, nuisance_order)]
    wide_basis = left_vectors[
        :,
        : min(left_vectors.shape[1], nuisance_order + 2),
    ]
    target_projector = projector(scenario.Aw)
    identity = np.eye(scenario.Aw.shape[0])

    # Principle-matched comparison adapters remain external to GME-QS.
    fine_external_basis = r3.build_Bw(
        estimates["fine"],
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    base_methods["CM-FPBF-AD"] = make_qs(
        scenario.Aw,
        wide_basis,
        "qace",
    )
    base_methods["PCPT-ISRJ-AD"] = make_qs(
        scenario.Aw,
        fine_external_basis,
        "kelly",
    )

    methods: dict[str, Callable] = dict(base_methods)
    methods["ME-Parametric"] = make_qs(
        scenario.Aw,
        parametric_basis,
        "kelly",
    )
    methods["ME-Residual"] = make_qs(
        scenario.Aw,
        residual_basis,
        "kelly",
    )

    for alpha in (0.00, 0.02, 0.05):
        data_basis = orth((identity - alpha * target_projector) @ wide_basis)
        methods[f"Wide-Data-a{alpha:.2f}"] = make_qs(
            scenario.Aw,
            data_basis,
            "kelly",
        )
        methods[f"Wide-Data-a{alpha:.2f}-QC"] = make_qs(
            scenario.Aw,
            data_basis,
            "qace",
        )
        bridge_basis = orth(np.column_stack([coarse_basis, data_basis]))
        methods[f"ME-Bridge-a{alpha:.2f}"] = make_qs(
            scenario.Aw,
            bridge_basis,
            "kelly",
        )
        methods[f"ME-Bridge-a{alpha:.2f}-QC"] = make_qs(
            scenario.Aw,
            bridge_basis,
            "qace",
        )

    for alpha in (1e-6, 1e-3, 1e-2):
        protected_basis = orth((identity - alpha * target_projector) @ principal_basis)
        methods[f"PCA-Protected-a{alpha:g}"] = make_qs(
            scenario.Aw,
            protected_basis,
            "kelly",
        )

    for alpha in (0.20, 0.45):
        profile_basis = orth((identity - alpha * target_projector) @ parametric_basis)
        methods[f"ME-Profile-a{alpha:.2f}"] = make_qs(
            scenario.Aw,
            profile_basis,
            "kelly",
        )

    for magnitude in (0.004, 0.006):
        shifted_parameters = np.asarray(estimates["fine"], dtype=float).copy()
        target = np.asarray(scenario.target, dtype=float)
        for index in range(len(shifted_parameters)):
            delta = shifted_parameters[index] - target
            if np.linalg.norm(delta) < 1e-9:
                delta = np.array([1.0, 0.0])
            perpendicular = np.array([delta[1], -delta[0]]) / (
                np.linalg.norm(delta) + 1e-12
            )
            shifted_parameters[index] = np.clip(
                shifted_parameters[index] + magnitude * perpendicular,
                0.02,
                0.98,
            )
        shifted_basis = r3.build_Bw(
            shifted_parameters,
            scenario.Sinv,
            scenario.Nr,
            scenario.Nd,
        )
        methods[f"Shifted-Perp-{magnitude:.3f}"] = make_qs(
            scenario.Aw,
            shifted_basis,
            "kelly",
        )
        methods[f"Shifted-Perp-{magnitude:.3f}-QC"] = make_qs(
            scenario.Aw,
            shifted_basis,
            "qace",
        )

    grid_protected_basis = orth((identity - 0.25 * target_projector) @ coarse_basis)
    methods["Grid-to-Protected"] = make_qs(
        scenario.Aw,
        grid_protected_basis,
        "kelly",
    )

    metadata = {
        "params": parameters,
        "coarse": coarse,
        "fit": r3.fit_objective(
            parameters.ravel(),
            scenario.XLw,
            scenario.Sinv,
            scenario.Nr,
            scenario.Nd,
        ),
        "sin2": r3.canonical_sin2(scenario.Aw, parametric_basis),
        "fine_sin2": r3.canonical_sin2(
            scenario.Aw,
            fine_external_basis,
        ),
        "condition": (
            float(np.linalg.cond(parametric_basis.conj().T @ parametric_basis))
            if parametric_basis.shape[1]
            else 1.0
        ),
    }
    return methods, metadata


def jobs() -> list[tuple[str, float, dict[str, Any], float]]:
    """Return the locked 20-regime experiment list."""
    base = {
        "K": 120,
        "L": 6,
        "J_true": 2,
        "delta": 0.03,
        "mismatch_sigma": 0.0,
    }
    scenarios: list[tuple[str, float, dict[str, Any], float]] = []
    for jammer_to_noise in (10, 18, 26, 30):
        scenarios.append(("JNR", jammer_to_noise, base.copy(), jammer_to_noise))
    for snapshot_count in (60, 120, 240):
        scenarios.append(("K", snapshot_count, dict(base, K=snapshot_count), 18))
    for nuisance_order in (1, 2, 3, 4):
        scenarios.append(("J", nuisance_order, dict(base, J_true=nuisance_order), 18))
    for separation in (0.012, 0.020, 0.030, 0.050, 0.080):
        scenarios.append(("Overlap", separation, dict(base, delta=separation), 18))
    for mismatch in (0.0, 0.12, 0.24, 0.36):
        scenarios.append(
            ("Mismatch", mismatch, dict(base, mismatch_sigma=mismatch), 18)
        )
    return scenarios


def cuts_cached(scenario: Any, sample_count: int, **kwargs: Any) -> np.ndarray:
    """Generate deterministic CUT samples with cached covariance factorization."""
    return _cuts_cached(scenario, sample_count, **kwargs)


def calibrate(
    scenario: Any,
    methods: dict[str, Callable],
    names: list[str],
    sample_count: int,
    seed: int,
    *,
    robust: bool = True,
    chunk: int = 2000,
) -> dict[str, float]:
    """Calibrate each statistic on the nominal or robust JNR grid."""
    thresholds: dict[str, float] = {}
    grid = JNR_GRID if robust else (18.0,)
    for name in names:
        quantiles: list[float] = []
        for grid_index, jammer_to_noise in enumerate(grid):
            samples: list[np.ndarray] = []
            completed = 0
            while completed < sample_count:
                batch_size = min(chunk, sample_count - completed)
                null_samples = scenario.Sinv @ cuts_cached(
                    scenario,
                    batch_size,
                    H1=False,
                    JNR_dB=jammer_to_noise,
                    seed=seed + 100000 + grid_index * 10007 + completed,
                )
                samples.append(methods[name](null_samples))
                completed += batch_size
            quantiles.append(float(np.quantile(np.concatenate(samples), 1 - PFA)))
        thresholds[name] = max(quantiles)
    return thresholds


def evaluate(
    scenario: Any,
    methods: dict[str, Callable],
    names: list[str],
    thresholds: dict[str, float],
    detection_trials: int,
    false_alarm_trials: int,
    seed: int,
    evaluation_jnr: float,
    chunk: int = 5000,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate detection and worst-grid empirical false-alarm probabilities."""
    hits = {name: 0 for name in names}
    completed = 0
    while completed < detection_trials:
        batch_size = min(chunk, detection_trials - completed)
        target_samples = scenario.Sinv @ cuts_cached(
            scenario,
            batch_size,
            H1=True,
            SNR_dB=SNR_DB,
            JNR_dB=evaluation_jnr,
            seed=seed + 200000 + completed,
        )
        for name in names:
            hits[name] += int(np.sum(methods[name](target_samples) > thresholds[name]))
        completed += batch_size
    detection_probability = {name: hits[name] / detection_trials for name in names}

    worst_false_alarm = {name: 0.0 for name in names}
    for grid_index, jammer_to_noise in enumerate(JNR_GRID):
        false_alarms = {name: 0 for name in names}
        completed = 0
        while completed < false_alarm_trials:
            batch_size = min(chunk, false_alarm_trials - completed)
            null_samples = scenario.Sinv @ cuts_cached(
                scenario,
                batch_size,
                H1=False,
                JNR_dB=jammer_to_noise,
                seed=seed + 300000 + grid_index * 10007 + completed,
            )
            for name in names:
                false_alarms[name] += int(
                    np.sum(methods[name](null_samples) > thresholds[name])
                )
            completed += batch_size
        for name in names:
            worst_false_alarm[name] = max(
                worst_false_alarm[name],
                false_alarms[name] / false_alarm_trials,
            )
    return detection_probability, worst_false_alarm
