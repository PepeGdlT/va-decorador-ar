import unittest

from scripts.evaluar_aruco import positive, summarize


class ComparisonTest(unittest.TestCase):
    def test_only_complete_pairs_contribute_to_medians(self):
        rows = [
            dict(altura_real_cm=100, altura_sin_cm=112, altura_con_cm=95),
            dict(altura_real_cm=150, altura_sin_cm=151, fallo_con="sin marcador"),
            dict(altura_sin_cm=144, altura_con_cm=145),
        ]
        report = summarize(rows)
        self.assertIn("altura: 1/3", report)
        self.assertIn("12.00 / 5.00 cm", report)
        self.assertIn("pared: 0/3", report)
        self.assertNotIn("error_altura_sin_cm", rows[1])

    def test_outlier_changes_mean(self):
        rows = [
            dict(altura_real_cm=100, altura_sin_cm=110, altura_con_cm=x)
            for x in (100, 100, 190)
        ]
        report = summarize(rows)
        self.assertIn("10.00 / 30.00 cm", report)
        self.assertIn("10.00 / 0.00 cm", report)
        self.assertIn("Mejora en 2/3", report)

    def test_measures(self):
        self.assertEqual(positive("169,5"), 169.5)
        for value in ("0", "-2", "inf", "nan"):
            with self.assertRaises(ValueError):
                positive(value)
