#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "ERROR: python3 is not available. Install Python 3.12 or later." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
source .venv/bin/activate

READY_MARKER=.venv/.gme_qs_ready_v1_0_1
if [ ! -f "$READY_MARKER" ] || ! python3 -c 'import numpy,pandas,matplotlib,PIL,gme_qs' >/dev/null 2>&1; then
  echo "[setup] Installing the locked numerical and document environment ..."
  python3 -m pip install --upgrade pip
  python3 -m pip install -r requirements-lock.txt
  python3 -m pip install -e .
  rm -f .venv/.gme_qs_ready .venv/.gme_qs_ready_v1_0_0
  touch "$READY_MARKER"
else
  python3 -m pip install -e . --quiet
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

MODE=${1:---smoke}
case "$MODE" in
  --smoke)
    echo "[GME-QS] Functional smoke test"
    python3 scripts/smoke_test.py
    ;;
  --quick)
    echo "[GME-QS] Fresh 20-regime quick run"
    rm -rf results/generated figures/generated
    python3 scripts/run_all.py --quick
    ;;
  --development)
    echo "[GME-QS] Fresh development-count run"
    rm -rf results/generated figures/generated
    python3 scripts/run_all.py --development
    ;;
  --official)
    echo "[GME-QS] Fresh official Monte Carlo reproduction"
    rm -rf results/generated figures/generated
    python3 scripts/run_all.py
    python3 scripts/run_extreme_overlap_ablation.py
    python3 scripts/verify_release.py --compare-generated
    ;;
  --resume-official)
    echo "[GME-QS] Resume official Monte Carlo reproduction"
    python3 scripts/run_all.py --skip-existing
    if [ ! -f results/generated/ablation/targeted_extreme_overlap_ablation.csv ]; then
      python3 scripts/run_extreme_overlap_ablation.py
    fi
    python3 scripts/verify_release.py --compare-generated
    ;;
  --figures-only)
    echo "[GME-QS] Regenerating figures into figures/generated (locked figures remain untouched)"
    rm -rf figures/generated
    python3 scripts/make_figures.py --output figures/generated
    ;;
  --verify)
    echo "[GME-QS] Verifying locked manuscript-facing artifacts"
    python3 scripts/verify_release.py
    ;;
  *)
    echo "Usage: $0 [--smoke|--quick|--development|--official|--resume-official|--figures-only|--verify]" >&2
    exit 2
    ;;
esac
