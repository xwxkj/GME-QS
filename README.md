# ME-SAGE-QS

Python implementation of the Multi-Extremum Scenario-Adaptive Guarded-Ensemble Quotient-Subspace detector. Version 1.1.0-rc2. Authors: Kaijie Xu and Yaojun Wu.

The [results](results/) directory contains the workbook, five figures, simulation records and their SHA-256 checksums. To verify the supplied results, run

```sh
python3 main.py --verify
```

To repeat all four experiments, start from a separate copy with an empty `results/` directory and run `python3 main.py`. Use 64-bit Python 3.12 or later on macOS or Windows, with Times New Roman installed for figure export. See [settings.py](code/settings.py) for the experiment parameters.

On Windows, use `python` instead of `python3`. Download the ZIP or clone with `git clone -c core.autocrlf=false https://github.com/xwxkj/GME-QS.git` to preserve the file checksums.
