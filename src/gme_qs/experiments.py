"""Reproducible evaluation and ablation protocols for GME-QS."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ._core import methodology as core
from .detector import construct_gme_qs


@dataclass(frozen=True)
class MonteCarloConfig:
    """Monte Carlo counts used by the manuscript experiments."""

    calibration_trials: int = 3000
    detection_trials: int = 10000
    false_alarm_trials: int = 10000
    chunk_size: int = 5000


OFFICIAL_CONFIG = MonteCarloConfig()
QUICK_CONFIG = MonteCarloConfig(80, 160, 160, 160)
DEVELOPMENT_CONFIG = MonteCarloConfig(500, 1500, 1500, 1500)


def scenario_jobs() -> list[tuple[str, float, dict[str, Any], float]]:
    """Return the locked 20-regime experiment list in manuscript order."""
    return core.jobs()


def run_evaluation_job(
    job_index: int,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    """Run one locked GME-QS scenario and all formal comparison methods."""
    sweep, value, scenario_kwargs, evaluation_jnr = scenario_jobs()[job_index]
    seed = 202607 + (job_index + 1) * 1000
    scenario = core.r3.make_scenario(seed=seed, **scenario_kwargs)
    methods, detector, metadata = construct_gme_qs(scenario, seed)

    evaluation_methods: dict[str, Callable] = {"Proposed GME-QS": detector}
    for name in (*core.FORMAL_EXTERNAL, "Oracle-QS"):
        if name in methods:
            evaluation_methods[name] = methods[name]

    method_names = list(evaluation_methods)
    thresholds = core.calibrate(
        scenario,
        evaluation_methods,
        method_names,
        config.calibration_trials,
        seed,
        robust=True,
        chunk=config.chunk_size,
    )
    detection_probability, false_alarm_probability = core.evaluate(
        scenario,
        evaluation_methods,
        method_names,
        thresholds,
        config.detection_trials,
        config.false_alarm_trials,
        seed,
        evaluation_jnr,
        chunk=config.chunk_size,
    )
    external_winner = max(
        (name for name in core.FORMAL_EXTERNAL if name in detection_probability),
        key=lambda name: detection_probability[name],
    )

    rows: list[dict[str, Any]] = []
    for method_name in method_names:
        proposed = method_name == "Proposed GME-QS"
        rows.append(
            {
                "Scenario": f"{sweep}={value:g}",
                "Sweep": sweep,
                "Value": value,
                "Method": method_name,
                "Pd": detection_probability[method_name],
                "WorstPfa": false_alarm_probability[method_name],
                "GeometryScore": metadata["geometry_score"],
                "EnergyConcentration": metadata["energy_concentration"],
                "SelectedBranch": metadata["selected_branch"] if proposed else "",
                "ExternalWinner": external_winner if proposed else "",
                "Margin": (
                    detection_probability["Proposed GME-QS"]
                    - detection_probability[external_winner]
                    if proposed
                    else ""
                ),
                "Mcal": config.calibration_trials,
                "Meval": config.detection_trials,
                "Mpfa": config.false_alarm_trials,
            }
        )
    return pd.DataFrame(rows)


def combine_evaluation_jobs(
    job_files: Iterable[Path], output_dir: Path
) -> pd.DataFrame:
    """Combine job CSVs and write the official evaluation tables."""
    files = sorted(job_files)
    if not files:
        raise FileNotFoundError("No evaluation job CSV files were found.")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    all_results.to_csv(output_dir / "gme_qs_all_results.csv", index=False)

    proposed = all_results[all_results["Method"] == "Proposed GME-QS"].copy()
    proposed.to_csv(output_dir / "gme_qs_vs_external.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "ScenarioPoints": len(proposed),
                "PositiveMargins": int((proposed["Margin"] > 0).sum()),
                "NonnegativeMargins": int((proposed["Margin"] >= 0).sum()),
                "MeanPd": proposed["Pd"].mean(),
                "MinPd": proposed["Pd"].min(),
                "WorstPfa": proposed["WorstPfa"].max(),
                "MeanMargin": proposed["Margin"].mean(),
                "MinMargin": proposed["Margin"].min(),
            }
        ]
    )
    summary.to_csv(output_dir / "gme_qs_summary.csv", index=False)
    return summary


def run_ablation_job(
    job_index: int,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    """Run one scenario of the locked six-variant component ablation."""
    sweep, value, scenario_kwargs, evaluation_jnr = scenario_jobs()[job_index]
    seed = 202607 + (job_index + 1) * 1000
    scenario = core.r3.make_scenario(seed=seed, **scenario_kwargs)
    scenario.delta = scenario_kwargs.get("delta", 0.03)

    # The variant construction in the research core is retained verbatim so
    # the published ablation numbers remain reproducible.
    variants, metadata = _build_locked_ablation_variants(scenario, seed)
    robust_names = [
        name for name in variants if name != "A5: nominal-JNR calibration only"
    ]
    thresholds = core.calibrate(
        scenario,
        variants,
        robust_names,
        config.calibration_trials,
        seed,
        robust=True,
        chunk=config.chunk_size,
    )
    thresholds.update(
        core.calibrate(
            scenario,
            variants,
            ["A5: nominal-JNR calibration only"],
            config.calibration_trials,
            seed + 77,
            robust=False,
            chunk=config.chunk_size,
        )
    )
    detection_probability, false_alarm_probability = core.evaluate(
        scenario,
        variants,
        list(variants),
        thresholds,
        config.detection_trials,
        config.false_alarm_trials,
        seed,
        evaluation_jnr,
        chunk=config.chunk_size,
    )
    return pd.DataFrame(
        [
            {
                "Scenario": f"{sweep}={value:g}",
                "Sweep": sweep,
                "Value": value,
                "Variant": name,
                "Pd": detection_probability[name],
                "MaxPfa": false_alarm_probability[name],
                "FitObjective": metadata["fit"],
                "QuotientSin2": metadata["sin2"],
                "ConditionNumber": metadata["condition"],
                "Mcal": config.calibration_trials,
                "Meval": config.detection_trials,
                "Mpfa": config.false_alarm_trials,
            }
            for name in variants
        ]
    )


def _build_locked_ablation_variants(
    scenario: Any, seed: int
) -> tuple[dict[str, Callable], dict[str, Any]]:
    """Construct the six variants reported in the final manuscript."""
    full_methods, full_detector, full_meta = construct_gme_qs(scenario, seed)
    _, single_detector, _ = construct_gme_qs(
        scenario,
        seed,
        search_mode="single",
    )
    _, no_gate_detector, _ = construct_gme_qs(
        scenario,
        seed,
        quotient_gate=False,
    )
    _, no_geometry_detector, _ = construct_gme_qs(
        scenario,
        seed,
        use_geometry_gate=False,
    )
    variants = {
        "Full GME-QS": full_detector,
        "A1: single-start nuisance search": single_detector,
        "A2: no quotient-preservation gate": no_gate_detector,
        "A3: parametric branch only": full_methods["ME-Parametric"],
        "A4: no geometry gate (core fusion)": no_geometry_detector,
        "A5: nominal-JNR calibration only": full_detector,
    }
    return variants, full_meta


def combine_ablation_jobs(job_files: Iterable[Path], output_dir: Path) -> pd.DataFrame:
    """Combine ablation jobs and write manuscript tables."""
    files = sorted(job_files)
    if not files:
        raise FileNotFoundError("No ablation job CSV files were found.")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    all_results.to_csv(output_dir / "gme_qs_ablation_all.csv", index=False)

    summary = all_results.groupby("Variant", as_index=False).agg(
        MeanPd=("Pd", "mean"),
        MinPd=("Pd", "min"),
        WorstPfa=("MaxPfa", "max"),
    )
    full_mean = float(
        summary.loc[summary["Variant"] == "Full GME-QS", "MeanPd"].iloc[0]
    )
    summary["MeanPdLossVsFull"] = full_mean - summary["MeanPd"]
    summary = summary.sort_values("MeanPd", ascending=False)
    summary.to_csv(output_dir / "gme_qs_ablation_summary.csv", index=False)

    grouped = all_results.groupby(["Sweep", "Variant"], as_index=False).agg(
        MeanPd=("Pd", "mean"),
        WorstPfa=("MaxPfa", "max"),
    )
    grouped.to_csv(output_dir / "gme_qs_ablation_by_sweep.csv", index=False)
    return summary
