# ME-SAGE-QS

Python code and simulation results for the Multi-Extremum Scenario-Adaptive Guarded-Ensemble Quotient-Subspace detector, version 1.1.0-rc2. The workbook, trial records and five figures from the macOS run are in [results/](results/).

Software authors: Kaijie Xu and Yaojun Wu.

## Verify the results

From the repository root, run

```sh
python3 main.py --verify
```

The command uses the Python standard library. It checks the source files, trial records, workbook and figures against the SHA-256 hashes in `results/manifest.json`. The supplied run reports `Result integrity: PASS` and `Completed tasks: 310`.

## Run the simulations

The simulations require 64-bit Python 3.12 or later on macOS or Windows. Install Times New Roman for figure export. The program generates the observations and installs missing Python dependencies in a project environment when needed.

| Command | Purpose |
| --- | --- |
| `python3 main.py` | Verify and package the supplied results. In a separate checkout with an empty `results/` directory, run all four experiments. |
| `python3 main.py --check` | Run a smaller functional test in a temporary directory. |
| `python3 main.py --pack-results` | Verify the archived files and write a ZIP in the directory above the repository. |

On Windows, use `python` in place of `python3`. Download the ZIP or clone with `git clone -c core.autocrlf=false https://github.com/xwxkj/GME-QS.git` to preserve the line endings used by the checksum verification. If the manifest status is `report_pending`, the default command rebuilds the workbook and figures from the saved trials.

## Experiments

| ID | Experiment | Tasks |
| --- | --- | ---: |
| E01 | Detection probability and false-alarm rate across five parameter sweeps | 200 |
| E02 | One-step and two-step detectors of Wang et al. under the homogeneous model | 30 |
| E03 | Sensitivity to the assumed interference order and to changes in order after calibration | 60 |
| E04 | Search methods at equal evaluation budgets and variability across learning records | 20 |

Each point in the main study uses ten independent learning records. The 20 sweep points cover 16 distinct parameter configurations because the five sweeps share a nominal configuration. Each occurrence of that configuration uses fresh records. Sample counts, parameter values and random seeds are in [code/settings.py](code/settings.py).

At 18 of the 20 sweep points, ME-SAGE-QS had a higher mean detection probability than the strongest method in the main comparison group. Five of these gains and both losses were significant after Holm adjustment at the 5% level. Fixed core fusion was evaluated separately. Its mean detection probability across the 20 points was 0.5919, compared with 0.5805 for ME-SAGE-QS.

## Results and figures

[Experiments.xlsx](results/Experiments.xlsx) contains the settings, detection and false-alarm counts, paired comparisons, calibration results and search statistics. The E02 worksheets give the single-snapshot reductions used for the one-step and two-step comparisons. [Wang et al. (2020)](https://doi.org/10.1016/j.dsp.2020.102757)

The five figures are available as 600 dpi PNGs and vector PDFs. The separation-axis labels in Figures 1 and 2 and the comparison-method legend in Figure 1 differ in wording or layout between the archive and the manuscript. Both use the same plotted data.

[records.json.gz](results/records.json.gz) contains the simulation records. [manifest.json](results/manifest.json) lists the software versions, task counts and file hashes.
