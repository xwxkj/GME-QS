"""Deterministic learning and comparison statistics."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import simulation as r3

JNR_GRID = (10.0, 18.0, 26.0, 30.0)
PFA = 0.01
SNR_DB = 18.0


def resolve_assumed_order(scenario: Any, assumed_order: int | None = None) -> int:
    """Resolve a detector input without changing the physical simulation order.

    Simulation and detector orders are supplied separately.
    """
    value = scenario.truep.shape[0] if assumed_order is None else assumed_order
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("assumed_order must be a positive integer")
    if value < 1 or value >= scenario.Aw.shape[0]:
        raise ValueError("assumed_order must lie between 1 and dimension - 1")
    return int(value)


def energy_A(samples: np.ndarray, target_basis: np.ndarray) -> np.ndarray:
    """Projected target-subspace energy for each sample column."""
    return r3.proj_energy(r3.orth(target_basis), samples)


def ace_A(samples: np.ndarray, target_basis: np.ndarray) -> np.ndarray:
    """Adaptive-coherence target statistic for each sample column."""
    energy = energy_A(samples, target_basis)
    norm_squared = np.sum(np.abs(samples) ** 2, axis=0)
    return energy / np.maximum(norm_squared, 1e-12)


def make_qs_cached(
    target_basis: np.ndarray,
    nuisance_basis: np.ndarray | None = None,
    kind: str = "kelly",
    mix: float = 0.04,
    *,
    kelly_constant: float = 1.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a cached quotient-subspace statistic.

    Parameters
    ----------
    target_basis:
        Whitened target basis.
    nuisance_basis:
        Candidate whitened nuisance basis.  ``None`` gives the target-only
        adaptive detector.
    kind:
        ``"kelly"`` for the Kelly-type quotient statistic, ``"qace"`` for
        quotient coherence, or ``"hybrid"`` for the WC-RAB adapter.
    mix:
        Hybrid denominator weight.
    """
    if not np.isfinite(kelly_constant) or kelly_constant <= 0:
        raise ValueError("kelly_constant must be positive and finite")
    dimension = target_basis.shape[0]
    nuisance_q = (
        np.zeros((dimension, 0), dtype=complex)
        if nuisance_basis is None
        else r3.orth(nuisance_basis)
    )
    projected_target = target_basis - nuisance_q @ (nuisance_q.conj().T @ target_basis)
    # Use the scale of the original target basis to reject numerical zero directions.
    u, sv, _ = np.linalg.svd(projected_target, full_matrices=False)
    scale = np.linalg.norm(target_basis, ord=2)
    quotient_q = u[:, sv > 1e-9 * max(target_basis.shape) * scale]
    combined_q = np.column_stack([nuisance_q, quotient_q])

    def statistic(samples: np.ndarray) -> np.ndarray:
        combined_energy = r3.proj_energy(combined_q, samples)
        nuisance_energy = r3.proj_energy(nuisance_q, samples)
        norm_squared = np.sum(np.abs(samples) ** 2, axis=0)
        quotient_energy = r3.proj_energy(quotient_q, samples)
        if kind == "qace":
            return quotient_energy / np.maximum(
                norm_squared - nuisance_energy,
                1e-12,
            )
        if kind == "hybrid":
            denominator = (
                1
                + mix * np.maximum(norm_squared - combined_energy, 0)
                + (1 - mix) * np.maximum(norm_squared - nuisance_energy, 1e-12)
            )
            return quotient_energy / denominator
        return quotient_energy / (
            kelly_constant + np.maximum(norm_squared - combined_energy, 0)
        )

    return statistic


def make_energy_cached(
    target_basis: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the adaptive matched-filter energy statistic."""
    target_q = r3.orth(target_basis)
    return lambda samples: r3.proj_energy(target_q, samples)


def make_ace_cached(
    target_basis: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the adaptive coherence estimator statistic."""
    target_q = r3.orth(target_basis)

    def statistic(samples: np.ndarray) -> np.ndarray:
        energy = r3.proj_energy(target_q, samples)
        norm_squared = np.sum(np.abs(samples) ** 2, axis=0)
        return energy / np.maximum(norm_squared, 1e-12)

    return statistic


def candidates_grid(scenario: Any, grid_n: int = 41) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the vectorized target-free spectral score on a square grid."""
    values = np.linspace(0.02, 0.98, grid_n)
    candidates = np.array(
        [(range_cell, doppler) for range_cell in values for doppler in values]
    )
    dictionary = np.column_stack(
        [
            r3.steering_vec(
                parameter,
                scenario.Nr,
                scenario.Nd,
                phase=None,
            )
            for parameter in candidates
        ]
    )
    whitened_dictionary = scenario.Sinv @ dictionary
    denominator = np.sum(np.abs(whitened_dictionary) ** 2, axis=0) + 1e-12
    response = whitened_dictionary.conj().T @ scenario.XLw
    scores = np.sum(np.abs(response) ** 2, axis=1) / denominator
    return candidates, scores.real


def greedy_from_candidates(
    scenario: Any,
    candidates: np.ndarray,
    scores: np.ndarray,
    nuisance_order: int,
    min_sep: float = 0.045,
) -> np.ndarray:
    """Retain separated high-score nuisance candidates."""
    del scenario  # retained in the signature for compatibility with the core
    chosen: list[np.ndarray] = []
    descending = np.argsort(scores)[::-1]
    for index in descending:
        candidate = candidates[index]
        if all(
            np.linalg.norm(candidate - np.asarray(previous)) >= min_sep
            for previous in chosen
        ):
            chosen.append(candidate)
        if len(chosen) >= nuisance_order:
            break
    while len(chosen) < nuisance_order:
        chosen.append(candidates[descending[len(chosen)]])
    return np.asarray(chosen)


def fit_obj(scenario: Any, parameters: np.ndarray) -> float:
    """Target-free normalized residual objective."""
    return float(
        r3.fit_objective(
            np.asarray(parameters).ravel(),
            scenario.XLw,
            scenario.Sinv,
            scenario.Nr,
            scenario.Nd,
        )
    )


def target_guard(
    scenario: Any,
    parameters: np.ndarray,
    threshold: float,
) -> tuple[bool, float]:
    """Evaluate the quotient-preservation gate."""
    nuisance_basis = r3.build_Bw(
        parameters,
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    score = float(r3.canonical_sin2(scenario.Aw, nuisance_basis))
    return score >= threshold, score


def refine_params(
    scenario: Any,
    initialization: np.ndarray,
    threshold: float = 0.05,
    passes: int = 3,
) -> np.ndarray:
    """Refine the deterministic fine-grid estimate."""
    best = np.asarray(initialization, dtype=float).copy()
    step = 0.030

    def score(parameters: np.ndarray) -> float:
        objective = fit_obj(scenario, parameters)
        admissible, quotient_score = target_guard(
            scenario,
            parameters,
            threshold,
        )
        if admissible:
            return objective
        return objective + 1.5 + 10 * (threshold - quotient_score) ** 2

    best_value = score(best)
    directions = (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
    )
    for _ in range(passes):
        improved = False
        for atom_index in range(len(best)):
            for direction in directions:
                direction_array = np.asarray(direction)
                local_candidates = []
                for profile_coordinate in (-1, -0.5, 0, 0.5, 1):
                    candidate = best.copy()
                    candidate[atom_index] = np.clip(
                        best[atom_index] + profile_coordinate * step * direction_array,
                        0.02,
                        0.98,
                    )
                    local_candidates.append(candidate)
                local_values = [score(candidate) for candidate in local_candidates]
                best_local_index = int(np.argmin(local_values))
                local_value = local_values[best_local_index]
                if local_value < best_value:
                    best = local_candidates[best_local_index]
                    best_value = local_value
                    improved = True
        step *= 0.75 if improved else 0.55
    return best


def fast_learn(
    scenario: Any,
    seed: int,
    grid_n_fine: int = 41,
    *,
    assumed_order: int | None = None,
) -> dict[str, np.ndarray]:
    """Construct deterministic baseline nuisance estimates."""
    nuisance_order = resolve_assumed_order(scenario, assumed_order)
    coarse_candidates, coarse_scores = candidates_grid(scenario, grid_n=11)
    coarse = greedy_from_candidates(
        scenario,
        coarse_candidates,
        coarse_scores,
        nuisance_order,
        min_sep=0.06,
    )
    fine_candidates, fine_scores = candidates_grid(scenario, grid_n=grid_n_fine)
    initialization = greedy_from_candidates(
        scenario,
        fine_candidates,
        fine_scores,
        nuisance_order,
        min_sep=0.045,
    )
    fine = refine_params(scenario, initialization, threshold=0.02, passes=3)
    pso = r3.pso_simple(
            scenario.XLw,
            scenario.Sinv,
            coarse,
            scenario.Nr,
            scenario.Nd,
            n_particles=6,
            n_iter=5,
            seed=seed + 99,
        )
    return {
        "coarse": coarse,
        "fine": fine,
        "pso": pso,
    }


def build_methods(
    scenario: Any,
    seed: int,
    *,
    assumed_order: int | None = None,
    kelly_constant: float = 1.0,
) -> tuple[dict[str, Callable], str, dict[str, np.ndarray]]:
    """Construct classical-form tests and common-domain comparisons."""
    estimates = fast_learn(
        scenario, seed, grid_n_fine=33, assumed_order=assumed_order
    )
    nuisance_order = resolve_assumed_order(scenario, assumed_order)
    coarse_basis = r3.build_Bw(
        estimates["coarse"],
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    pso_basis = r3.build_Bw(
        estimates["pso"],
        scenario.Sinv,
        scenario.Nr,
        scenario.Nd,
    )
    left_vectors, _, _ = np.linalg.svd(scenario.XLw, full_matrices=False)
    principal_basis = left_vectors[:, : max(1, nuisance_order)]

    methods: dict[str, Callable] = {
        "Kelly/ASD": make_qs_cached(
            scenario.Aw, None, "kelly", kelly_constant=kelly_constant
        ),
        "AMF": make_energy_cached(scenario.Aw),
        "ACE": make_ace_cached(scenario.Aw),
        "Grid-QS": make_qs_cached(
            scenario.Aw, coarse_basis, "kelly", kelly_constant=kelly_constant
        ),
        "PCA-NS-QS": make_qs_cached(
            scenario.Aw, principal_basis, "kelly", kelly_constant=kelly_constant
        ),
        "PSO-QS": make_qs_cached(
            scenario.Aw, pso_basis, "kelly", kelly_constant=kelly_constant
        ),
        "WC-RAB-Kelly": make_qs_cached(
            scenario.Aw,
            None,
            "hybrid",
            mix=0.18,
        ),
        "Oracle-QS": make_qs_cached(
            scenario.Aw, scenario.Bw_true, "kelly", kelly_constant=kelly_constant
        ),
    }
    return methods, "", estimates
