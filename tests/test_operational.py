"""Boundary checks for the paper's operating-point conventions (no datasets)."""
import unittest
import numpy as np
from calzsad import CALZSAD
from calzsad.method import (conformal_threshold, tail_image_score)
from calzsad.evaluation import (operating_point, budget_oracle_threshold, draw_calibration, aggregate_classes)


class OperatingPointTests(unittest.TestCase):
    def test_minimum_feasible_calibration_size(self):
        self.assertEqual(conformal_threshold(np.arange(19), .05), (18., True))
        self.assertEqual(conformal_threshold(np.arange(18), .05), (17., False))

    def test_equal_scores_are_declared_anomalous(self):
        row = operating_point([.1, .5, .5, .9], [0, 0, 1, 1], .5)
        self.assertEqual((row['tp'], row['fp']), (2, 1))
        self.assertEqual(row['fpr'], .5)
        self.assertAlmostEqual(row['f1'], .8)

    def test_budget_oracle_respects_false_alarm_constraint(self):
        scores = [.1, .2, .3, .4, .25, .35, .8]
        labels = [0, 0, 0, 0, 1, 1, 1]
        row = operating_point(scores, labels, budget_oracle_threshold(scores, labels, .25))
        self.assertEqual(row['fp'], 1)
        self.assertEqual(row['tp'], 2)
        self.assertAlmostEqual(row['f1'], 2/3)

    def test_class_draw_is_independent_of_other_calls(self):
        before = draw_calibration(2, 'MVTec/bottle', 100, 20)
        draw_calibration(2, 'MVTec/cable', 500, 20)
        np.testing.assert_array_equal(before, draw_calibration(2, 'MVTec/bottle', 100, 20))
        self.assertEqual(len(set(before)), 20)

    def test_tail_readout_includes_percentile_ties(self):
        np.testing.assert_array_equal(tail_image_score(np.array([[[1, 2], [8, 10]]]), .25), [10])
        np.testing.assert_array_equal(tail_image_score(np.ones((2, 3, 3))), [1, 1])

    def test_class_macro_is_not_image_pooled(self):
        rows = [operating_point([0, 1], [0, 1], .5),
                operating_point([1] * 10 + [2], [0] * 10 + [1], .5)]
        result = aggregate_classes(rows, .05)
        self.assertEqual(result['macro_fpr'], .5)
        self.assertAlmostEqual(result['pooled_fpr'], 10/11)
        self.assertEqual(result['compliance'], .5)

    def test_calzsad_class_matches_functional_api_and_tie_rule(self):
        normal_maps = np.arange(19, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), dtype=np.float32)
        test_maps = np.array([17.0, 18.0, 19.0], dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), dtype=np.float32)
        cal = CALZSAD(alpha=0.05).fit(normal_maps)
        ref_t, ref_ok = conformal_threshold(tail_image_score(normal_maps), 0.05)
        self.assertEqual((cal.threshold_, cal.feasible_, cal.n_calibration_), (ref_t, ref_ok, 19))
        np.testing.assert_array_equal(cal.predict(test_maps), [False, True, True])

    def test_calzsad_infeasible_default_and_strict_mode(self):
        with self.assertRaises(RuntimeError):
            CALZSAD(alpha=0.05).predict_scores([1.0])
        cal = CALZSAD(alpha=0.05).fit_scores(np.arange(18))
        self.assertEqual((cal.threshold_, cal.feasible_, cal.n_calibration_), (17.0, False, 18))
        with self.assertRaises(ValueError):
            CALZSAD(alpha=0.05, strict=True).fit_scores(np.arange(18))


if __name__ == '__main__':
    unittest.main()
