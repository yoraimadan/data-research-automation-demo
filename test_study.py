import unittest
import numpy as np
import pandas as pd
from study import KEY, match, paired, simulate


class StudyTests(unittest.TestCase):
    def test_reproducible(self):
        for a, b in zip(simulate(), simulate()):
            pd.testing.assert_frame_equal(a, b)

    def test_scope_and_amount(self):
        rows = pd.DataFrame([["A", "i-1", 90]], columns=KEY)
        ledger = pd.DataFrame([["B", "I1", 90, "x"], ["A", "I1", 91, "y"]],
                              columns=KEY + ["invoice"])
        self.assertEqual(match(rows, ledger, True).iloc[0], "")

    def test_collision(self):
        rows = pd.DataFrame([["A", "I-1", 90]], columns=KEY)
        ledger = pd.DataFrame([["A", "I1", 90, "x"], ["A", "I-1", 90, "y"]],
                              columns=KEY + ["invoice"])
        self.assertEqual(match(rows, ledger, False).iloc[0], "y")
        self.assertEqual(match(rows, ledger, True).iloc[0], "")

    def test_no_label_leakage(self):
        rows, ledger = simulate(50)
        self.assertTrue(match(rows, ledger, True).equals(
            match(rows.drop(columns="truth"), ledger, True)))

    def test_invalid_reference(self):
        rows, ledger = simulate(1)
        rows.loc[0, "ref"] = " - "
        with self.assertRaises(ValueError):
            match(rows, ledger, True)

    def test_known_pairs(self):
        a, b = np.zeros(6), np.ones(6)
        self.assertEqual(paired(a, b)["p"], 0.03125)
        self.assertEqual(paired(a, a)["p"], 1)
        self.assertEqual(paired(b, a)["delta"], -100)
