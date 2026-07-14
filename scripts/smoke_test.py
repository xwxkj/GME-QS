#!/usr/bin/env python3
"""Small cross-platform functional test for the GME-QS release."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gme_qs.experiments import QUICK_CONFIG, run_evaluation_job  # noqa: E402


def main() -> None:
    result = run_evaluation_job(0, QUICK_CONFIG)
    proposed = result[result.Method == "Proposed GME-QS"].iloc[0]
    assert 0.0 <= proposed.Pd <= 1.0
    assert 0.0 <= proposed.WorstPfa <= 1.0
    assert proposed.SelectedBranch
    print("GME-QS smoke test: PASS")
    print(
        f"scenario={proposed.Scenario}, Pd={proposed.Pd:.5f}, "
        f"WorstPfa={proposed.WorstPfa:.5f}, branch={proposed.SelectedBranch}"
    )


if __name__ == "__main__":
    main()
