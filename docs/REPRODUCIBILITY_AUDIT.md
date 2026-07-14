# Reproducibility audit

The release was executed from the terminal after the public-code cleanup.
The following manuscript-facing artifacts matched the fresh terminal run
exactly (numeric tolerance: `1e-12`, text fields: exact equality):

- `gme_qs_all_results.csv`
- `gme_qs_summary.csv`
- `gme_qs_vs_external.csv`
- `gme_qs_ablation_all.csv`
- `gme_qs_ablation_by_sweep.csv`
- `gme_qs_ablation_summary.csv`
- `targeted_extreme_overlap_ablation.csv`

The exact reproduced aggregate evaluation was:

| Quantity | Value |
|---|---:|
| Scenario points | 20 |
| Strict positive margins | 17 |
| Mean detection probability | 0.60573 |
| Worst empirical false-alarm probability | 0.0144 |
| Mean margin | +0.10329 |
| Minimum raw margin | -0.01540 |

Additional checks:

- `python -m unittest discover -s tests -v`: PASS
- `python scripts/smoke_test.py`: PASS
- `ruff check src/gme_qs/*.py scripts/*.py tests/*.py`: PASS
- `black --check src scripts tests`: public modules formatted
- DOCX rendered to eight pages and visually checked page by page
- All six figures regenerated from terminal CSV files in PNG and PDF
- Figure font request: Times New Roman

The verified combined terminal outputs are archived under
`reproduction/verified_terminal_run/`.
