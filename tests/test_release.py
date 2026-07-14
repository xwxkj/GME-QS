from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ReleaseConsistencyTest(unittest.TestCase):
    def test_official_summary(self):
        summary = pd.read_csv(ROOT / "results/evaluation/gme_qs_summary.csv").iloc[0]
        self.assertEqual(int(summary.ScenarioPoints), 20)
        self.assertEqual(int(summary.PositiveMargins), 17)
        self.assertAlmostEqual(float(summary.MeanPd), 0.60573, places=5)
        self.assertAlmostEqual(float(summary.WorstPfa), 0.0144, places=4)

    def test_algorithm_name(self):
        evaluation = pd.read_csv(ROOT / "results/evaluation/gme_qs_vs_external.csv")
        self.assertEqual(set(evaluation.Method), {"Proposed GME-QS"})
        ablation = pd.read_csv(ROOT / "results/ablation/gme_qs_ablation_summary.csv")
        self.assertIn("Full GME-QS", set(ablation.Variant))

    def test_figures_exist(self):
        for index in range(1, 7):
            matches = list((ROOT / "figures").glob(f"fig{index}_*.png"))
            self.assertEqual(len(matches), 1, f"Missing or duplicate Fig. {index}")


if __name__ == "__main__":
    unittest.main()
