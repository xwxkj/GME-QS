# Manuscript-code-result alignment

| Manuscript item | Code implementation | Result artifact |
|---|---|---|
| GME-QS detector construction | `src/gme_qs/detector.py::construct_gme_qs` | `results/evaluation/gme_qs_vs_external.csv` |
| Multi-extremum nuisance search | `src/gme_qs/_core/methodology.py::multi_extremum_search` | ablation A1 |
| Unified guarded codebook | `src/gme_qs/_core/methodology.py::build_codebook` | branch metadata in evaluation CSV |
| Core null-normalized fusion | `src/gme_qs/_core/fusion.py::make_fusion` | selected-branch and PFA columns |
| Learning-geometry gate | `src/gme_qs/detector.py::construct_gme_qs` | `GeometryScore`, `EnergyConcentration` |
| 20-regime protocol | `src/gme_qs/experiments.py::scenario_jobs` | `gme_qs_all_results.csv` |
| Formal evaluation | `scripts/run_evaluation.py` | `gme_qs_summary.csv` |
| Six-variant ablation | `scripts/run_ablation.py` | `gme_qs_ablation_summary.csv` |
| Extreme-overlap ablation | `scripts/run_extreme_overlap_ablation.py` | `targeted_extreme_overlap_ablation.csv` |
| Figs. 1-6 | `src/gme_qs/plotting.py` | `figures/fig1_*.{png,pdf}` through `fig6_*.{png,pdf}` |
| Manuscript synchronization | `scripts/format_manuscript.py` | `manuscript/GME_QS_TAES_Final.docx` |

## Locked naming

- Full method: **Guarded Multi-Extremum Quotient-Subspace detector (GME-QS)**.
- Evaluation CSV label: `Proposed GME-QS`.
- Ablation full-method label: `Full GME-QS`.
- Upper reference: `Oracle-QS`.

Only the locked name is used in the manuscript-facing interface.
