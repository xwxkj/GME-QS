# GME-QS

GME-QS is the public software implementation of the **Multi-Extremum
Scenario-Adaptive Guarded-Ensemble Quotient-Subspace detector (ME-SAGE-QS)**
described in the accompanying manuscript.

The repository name **GME-QS** is retained as the software-release name,
whereas **ME-SAGE-QS** denotes the detector name used in the manuscript.

## Release status

This repository contains the code, locked numerical results, publication
figures, and reproducibility checks used by the accompanying manuscript. The
implementation has been tested on macOS with Python 3.14 and in CI with Python
3.12. The nuisance order is treated as a prescribed or independently estimated
pre-CUT input.

The recent published methods in the comparison pool are represented by
principle-matched common-domain adapters. They are **not** end-to-end
reproductions of the native waveform, range-Doppler, or beamforming systems in
the cited articles.

## Locked results

| Quantity | Locked result |
|---|---:|
| Scenario points | 20 |
| Strict positive margins | 17 |
| Statistical ties | 2 |
| Negative margins | 1 |
| Mean detection probability | 0.60573 |
| Mean margin | +0.10329 |
| Minimum raw margin | -0.01540 |
| Worst empirical false-alarm probability | 0.0144 |

The component-ablation table and targeted extreme-overlap experiment are stored
under `results/ablation/`.

## Repository layout

```text
src/gme_qs/                 Importable Python package
scripts/run_evaluation.py   20-regime main evaluation
scripts/run_ablation.py     Six-variant component ablation
scripts/run_all.py          Resumable end-to-end runner
scripts/make_figures.py     Publication-figure generator
scripts/verify_release.py   Code/result/figure consistency audit
results/evaluation/         Locked terminal-produced evaluation CSV files
results/ablation/           Locked terminal-produced ablation CSV files
reproduction/               Verified terminal-run copies
figures/                    600-dpi PNG and vector PDF figures
```

## Quick start

```bash
git clone https://github.com/xwxkj/GME-QS.git
cd GME-QS
chmod +x RUN_GME_QS_ON_MAC.sh

# One-scenario functional test
./RUN_GME_QS_ON_MAC.sh --smoke

# Verify locked numerical results and figure hashes
./RUN_GME_QS_ON_MAC.sh --verify
```

A small 20-regime functional run is available through:

```bash
./RUN_GME_QS_ON_MAC.sh --quick
```

Quick-run probabilities are intentionally noisy and are not the manuscript
numbers.

## Official Monte Carlo reproduction

The locked protocol uses 3,000 calibration trials per JNR state, 10,000 H1
trials per scenario, 10,000 H0 audit trials per JNR state, and 800 null samples
per core-branch normalizer:

```bash
./RUN_GME_QS_ON_MAC.sh --official
```

If interrupted:

```bash
./RUN_GME_QS_ON_MAC.sh --resume-official
```

At completion, the runner compares every newly generated evaluation and
ablation CSV against the locked release CSVs. A successful run ends with a JSON
report whose `status` is `PASS`.

## Figure regeneration

Every figure is generated from terminal CSV outputs and saved as both 600-dpi
PNG and vector PDF:

```bash
./RUN_GME_QS_ON_MAC.sh --figures-only
```

Generated figures are written to `figures/generated/`; locked release figures
in `figures/` are never overwritten.

## Development checks

```bash
python3 -m pip install -e '.[dev]'
python3 -m unittest discover -s tests -v
ruff check src scripts tests
black --check src scripts tests
```

## Citation

Citation metadata are provided in `CITATION.cff`. Until the accompanying paper
is published, cite the repository release and include the release tag or commit
hash used for the experiment.

## License

A software license has not yet been selected. See `LICENSE_NOT_SELECTED.md`
before making the repository public.
