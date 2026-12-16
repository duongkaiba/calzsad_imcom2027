"""Boundary checks for the paper's operating-point conventions (no datasets)."""
import unittest
import numpy as np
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


if __name__ == '__main__':
    unittest.main()
