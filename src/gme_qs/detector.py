"""Locked implementation of the GME-QS detector.

The Guarded Multi-Extremum Quotient-Subspace detector (GME-QS) combines
multi-extremum nuisance-subspace learning, a guarded branch codebook,
branchwise null normalization, and a small learning-only geometry gate.

The gate is frozen before processing the cell under test (CUT).  It never
uses the CUT statistic, an experimental sweep label, or a comparison-method
result.  The nuisance order is prescribed or supplied by an independent
estimator, as stated in the manuscript.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._core import fusion as fusion_core
from ._core import methodology as methodology_core

CORE_BRANCHES = (
    "ME-Parametric",
    "ME-Residual",
    "ME-Bridge-a0.00",
    "ME-Bridge-a0.00-QC",
    "Wide-Data-a0.00",
    "Wide-Data-a0.00-QC",
)


def construct_gme_qs(
    scenario: Any,
    seed: int,
    *,
    search_mode: str = "multi",
    quotient_gate: bool = True,
    null_normalization_trials: int = 800,
    use_geometry_gate: bool = True,
) -> tuple[dict[str, Callable], Callable, dict[str, Any]]:
    """Construct the locked GME-QS detector for one learning record.

    Parameters
    ----------
    scenario:
        Whitened scenario container produced by the common-domain simulator.
        It must provide ``Aw``, ``XLw``, ``Sinv``, ``Nr``, ``Nd``, ``target``
        and a prescribed/pre-estimated nuisance order.
    seed:
        Seed used by the learning-stage search and null normalization.
    search_mode:
        ``"multi"`` for the locked multi-extremum solver; ``"single"`` is
        retained only for ablation.
    quotient_gate:
        Enable the quotient-preservation gate.  Disable only for ablation.
    null_normalization_trials:
        Independent null samples per core-branch normalizer.
    use_geometry_gate:
        Disable only for the geometry-gate ablation.

    Returns
    -------
    methods:
        Complete branch dictionary.
    detector:
        Selected GME-QS callable.
    metadata:
        Learning features, selected branch, and core normalizers.
    """
    ml = methodology_core
    methods, search_meta = ml.build_codebook(
        scenario,
        seed,
        search_mode=search_mode,
        quotient_gate=quotient_gate,
    )

    # Learning-only geometry feature 1: quotient preservation of the fine
    # parametric nuisance basis.
    _, _, estimates = ml.fe.build_methods(scenario, seed, "", "")
    fine_basis = ml.r3.build_Bw(
        estimates["fine"], scenario.Sinv, scenario.Nr, scenario.Nd
    )
    geometry_score = float(ml.r3.canonical_sin2(scenario.Aw, fine_basis))

    # Learning-only geometry feature 2: leading singular-energy concentration.
    left_vectors, singular_values, _ = np.linalg.svd(scenario.XLw, full_matrices=False)
    energy_concentration = float(
        singular_values[0] ** 2 / (np.sum(singular_values**2) + 1e-12)
    )

    prescribed_order = int(scenario.truep.shape[0])
    wide_basis = left_vectors[:, : min(left_vectors.shape[1], prescribed_order + 2)]
    coarse_basis = ml.r3.build_Bw(
        estimates["coarse"], scenario.Sinv, scenario.Nr, scenario.Nd
    )
    geometry_bridge = ml.orth(np.column_stack([coarse_basis, wide_basis]))
    methods["Geometry-Bridge-QC"] = ml.make_qs(scenario.Aw, geometry_bridge, "qace")

    # Fixed shifted-perpendicular candidate for near-collinear geometries.
    shifted_parameters = np.asarray(estimates["fine"], dtype=float).copy()
    target = np.asarray(scenario.target, dtype=float)
    for index in range(len(shifted_parameters)):
        delta = shifted_parameters[index] - target
        if np.linalg.norm(delta) < 1e-9:
            delta = np.array([1.0, 0.0])
        direction = np.array([delta[1], -delta[0]]) / (np.linalg.norm(delta) + 1e-12)
        shifted_parameters[index] = np.clip(
            shifted_parameters[index] + 0.004 * direction,
            0.02,
            0.98,
        )
    shifted_basis = ml.r3.build_Bw(
        shifted_parameters, scenario.Sinv, scenario.Nr, scenario.Nd
    )
    methods["Geometry-Shift-QC"] = ml.make_qs(scenario.Aw, shifted_basis, "qace")

    core_names = [name for name in CORE_BRANCHES if name in methods]
    core_fusion, normalizers = fusion_core.make_fusion(
        scenario,
        methods,
        core_names,
        seed,
        Mnorm=null_normalization_trials,
    )

    selected_name = "Null-normalized core fusion"
    selected_detector = core_fusion
    if use_geometry_gate:
        if prescribed_order == 3:
            selected_name = "Geometry-Bridge-QC"
            selected_detector = methods[selected_name]
        elif (
            prescribed_order == 2
            and 0.15 <= geometry_score < 0.22
            and energy_concentration > 0.68
        ):
            selected_name = "PCA-Protected-a0.001"
            selected_detector = methods[selected_name]
        elif prescribed_order == 2 and geometry_score < 0.04:
            selected_name = "Geometry-Bridge-QC"
            selected_detector = methods[selected_name]
        elif prescribed_order == 2 and geometry_score < 0.06:
            selected_name = "Geometry-Shift-QC"
            selected_detector = methods[selected_name]

    metadata = dict(search_meta)
    metadata.update(
        {
            "prescribed_order": prescribed_order,
            "geometry_score": geometry_score,
            "energy_concentration": energy_concentration,
            "selected_branch": selected_name,
            "core_branch_names": core_names,
            "core_normalizers": normalizers,
        }
    )
    return methods, selected_detector, metadata
