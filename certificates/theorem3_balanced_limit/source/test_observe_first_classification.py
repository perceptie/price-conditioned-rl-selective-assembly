from fractions import Fraction as F
import copy
import json
from pathlib import Path
import unittest

import observe_first_classification as c


class ClassificationTests(unittest.TestCase):
    def test_stopping_envelope_against_exhaustive_cumulative_marginals(self):
        for numerator in range(-12, 13):
            k = F(numerator, 4)
            for slope in (F(1, 3), F(1), F(5, 2)):
                for minimum in (0, 1, 3):
                    values = {q: sum((k-slope*d for d in range(q)), F(0))
                              for q in range(minimum, 40)}
                    exact = c.envelope(k, slope, minimum)
                    best = max(values.values())
                    self.assertEqual(exact["value"], best)
                    self.assertEqual(exact["maximizers"],
                                     [q for q, value in values.items() if value == best])

    def test_signed_total_variance_identity_through_both_sides_of_balance(self):
        for s in (F(41, 4), F(401, 4)):
            for d in (-2, 0, 2):
                for q in range(1, 7):
                    for j in range(3):
                        old = 1/(s-d) + 1/(s+d+j)
                        new = 1/(s-d+q) + 1/(s+d+j-q)
                        delta = (2*s+j)*q*(q-2*d-j)/(
                            (s-d)*(s+d+j)*(s-d+q)*(s+d+j-q))
                        self.assertEqual(new-old, delta)

    def test_fail_closed_profile_digest_and_input_types(self):
        with self.assertRaises(TypeError):
            c.envelope(.5, F(1))
        with self.assertRaises(ValueError):
            c.envelope(F(1), F(0))
        with self.assertRaises(ValueError):
            c.envelope(F(1), F(1), True)
        root = Path(__file__).resolve().parent
        path = next(p for p in (
            root/"coefficient_input.json", root.parent/"coefficient_input.json",
            root/"results/commit_boundary_coefficient_001/report.json") if p.exists())
        data = json.loads(path.read_text())
        with self.assertRaises(ValueError):
            c.derive(data, "0"*64)
        changed = copy.deepcopy(data)
        changed["cases"][0]["theta"] = "0"
        with self.assertRaises(ValueError):
            c.derive(changed, c.EXPECTED_REPORT_SHA256)
        rows = c.derive(data, c.EXPECTED_REPORT_SHA256)
        self.assertTrue(rows[0]["zero_lt_K_lt_slope"])
        self.assertTrue(rows[1]["K_strictly_negative"])
        self.assertEqual(rows[1]["unrestricted_value_minus_commit_coefficient_enclosure"],
                         (F(0), F(0)))
        self.assertTrue(all(row["forced_read_leading_maximizing_count"] == 1 for row in rows))


if __name__ == "__main__":
    unittest.main()
