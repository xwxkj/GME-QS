# Terminal reproduction guide (macOS/Linux)

## 1. Enter the repository

After cloning or unpacking the repository:

```bash
cd GME-QS
chmod +x RUN_GME_QS_ON_MAC.sh
```

## 2. Validate the installation

```bash
./RUN_GME_QS_ON_MAC.sh --smoke
```

Expected final line:

```text
GME-QS smoke test: PASS
```

## 3. Verify locked artifacts

```bash
./RUN_GME_QS_ON_MAC.sh --verify
```

The JSON report must contain:

```json
"status": "PASS"
```

## 4. Regenerate figures

```bash
./RUN_GME_QS_ON_MAC.sh --figures-only
```

Generated figures are written to `figures/generated/`.

## 5. Run a small 20-regime functional sweep

```bash
./RUN_GME_QS_ON_MAC.sh --quick
cat results/generated/evaluation/gme_qs_summary.csv
```

Quick-run probabilities are noisy and are not the locked paper numbers.

## 6. Run the official experiment

```bash
./RUN_GME_QS_ON_MAC.sh --official
```

If interrupted:

```bash
./RUN_GME_QS_ON_MAC.sh --resume-official
```

The final verification report must return `PASS`.

## Locked software environment

The reference macOS run used Python 3.14.6 with NumPy 2.5.1, pandas 3.0.3,
and Matplotlib 3.11.0. The numerical seed base is 202607. BLAS thread counts
are forced to one by the shell runner to improve reproducibility.
