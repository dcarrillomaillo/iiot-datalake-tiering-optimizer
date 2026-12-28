"""Unit tests for the IIoT Cloud Data Lake biconvex optimizer, gradients, and KKT certification."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config_params as cp  # noqa: E402
from src.kkt import verify_kkt  # noqa: E402
from src.model import DataLakeModel  # noqa: E402


class TestDataLakeOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = DataLakeModel()
        opt_path = ROOT_DIR / "results" / "optimal_solution.json"
        cls.opt_data = json.loads(opt_path.read_text(encoding="utf-8"))

    def test_calibrated_config_dimensions(self) -> None:
        self.assertEqual(cp.N_PARTITIONS, 5)
        self.assertEqual(cp.N_TIERS, 3)
        self.assertAlmostEqual(float(np.sum(cp.D)), 10.0, places=6)
        self.assertGreater(cp.ALPHA, 0.0)
        self.assertGreater(cp.BETA, 0.0)
        self.assertGreater(cp.R_MAX, 1.0)

    def test_analytical_gradient_matches_finite_differences(self) -> None:
        sol = self.opt_data["optimal_solution"]
        x = np.asarray(sol["x"], dtype=float)
        r = np.asarray(sol["r"], dtype=float)
        z = self.model.pack(x, r)

        grad_analytic = self.model.gradient(z, scaled=False)
        eps = 1e-6
        grad_num = np.zeros_like(z)
        for i in range(len(z)):
            step = np.zeros_like(z)
            step[i] = eps
            grad_num[i] = (self.model.cost(z + step) - self.model.cost(z - step)) / (2.0 * eps)

        np.testing.assert_allclose(grad_analytic, grad_num, rtol=1e-4, atol=1e-4)

    def test_optimal_solution_cost_feasibility_and_kkt(self) -> None:
        sol = self.opt_data["optimal_solution"]
        kkt_info = self.opt_data["kkt"]
        x = np.asarray(sol["x"], dtype=float)
        r = np.asarray(sol["r"], dtype=float)
        lam = np.asarray(kkt_info["lambda"], dtype=float)
        mu = np.asarray(kkt_info["mu"], dtype=float)

        z = self.model.pack(x, r)
        storage, access, total = self.model.cost_breakdown(z)
        self.assertAlmostEqual(total, sol["C_star_eur_month"], places=4)
        self.assertAlmostEqual(total, 183.4087, places=3)
        self.assertLess(storage, access)
        self.assertLess(self.model.max_violation(z), 1e-5)

        kkt_check = verify_kkt(self.model, x, r, lam, mu, tol=1e-3)
        self.assertTrue(kkt_check["kkt_satisfied"], f"KKT check failed: {kkt_check}")

    def test_baselines_csv_confirms_savings_over_lz4(self) -> None:
        df = pd.read_csv(ROOT_DIR / "results" / "baselines_comparison.csv")
        lz4_row = df[df["strategy"].str.contains("LZ4", na=False)].iloc[0]
        opt_row = df[df["strategy"].str.contains("OPT-Cont", na=False)].iloc[0]

        self.assertTrue(bool(lz4_row["feasible"]))
        self.assertTrue(bool(opt_row["feasible"]))
        saving_pct = (lz4_row["total_eur"] - opt_row["total_eur"]) / lz4_row["total_eur"] * 100.0
        self.assertAlmostEqual(saving_pct, 35.786, places=2)


if __name__ == "__main__":
    unittest.main()
