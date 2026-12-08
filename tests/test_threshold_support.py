"""Behavior of the scalar calibration floor on sparse benign samples."""

import unittest

import numpy as np

from src.utils import empirical_alarm_threshold


class ThresholdSupportTests(unittest.TestCase):
    def test_small_benign_holdout_falls_back_to_floor(self):
        probabilities = np.array([[0.6, 0.4, 0], [0.7, 0.3, 0], [0.8, 0.2, 0], [0.2, 0.8, 0]])
        labels = np.array([0, 0, 0, 1])
        threshold, details = empirical_alarm_threshold(
            probabilities, labels, target_far=0.01, floor=0.5, min_benign_rows=1000
        )
        self.assertEqual(threshold, 0.5)
        self.assertTrue(details["insufficient_benign_support"])
        self.assertEqual(details["calibration_rule"], "insufficient_benign_support_floor_fallback")

    def test_sufficient_benign_holdout_keeps_empirical_quantile(self):
        q = np.linspace(0.0, 0.8, 2000)
        probabilities = np.column_stack((1 - q, q, np.zeros(2000)))
        labels = np.zeros(2000, dtype=int)
        threshold, details = empirical_alarm_threshold(
            probabilities, labels, target_far=0.01, floor=0.5, min_benign_rows=1000
        )
        self.assertGreater(threshold, 0.7)
        self.assertFalse(details["insufficient_benign_support"])

    def test_default_preserves_legacy_rule(self):
        probabilities = np.array([[0.9, 0.1, 0], [0.2, 0.8, 0]])
        labels = np.array([0, 1])
        threshold, details = empirical_alarm_threshold(probabilities, labels, target_far=0.5, floor=0.5)
        self.assertEqual(threshold, 0.5)
        self.assertFalse(details["insufficient_benign_support"])
