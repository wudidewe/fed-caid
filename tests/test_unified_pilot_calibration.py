import json
import unittest

import numpy as np
from scipy.stats import binom

from src.unified_pilot_calibration import fallback_policy


class TestUnifiedPilotCalibration(unittest.TestCase):
    def test_minimum_support_with_zero_or_undersized_rosters(self):
        receipt = fallback_policy([[], [.8] * 298])
        self.assertEqual(receipt['min_benign_rows'], 299)
        self.assertLess(1 - .99**298, .95)
        self.assertGreaterEqual(1 - .99**299, .95)
        self.assertEqual(receipt['donors'], [])
        self.assertIsNone(receipt['pooled_threshold'])
        self.assertEqual(receipt['targeted_thresholds'], [1., 1.])
        self.assertEqual(receipt['communication']['histogram_upload_bytes'], 0)

    def test_frozen_scores_and_threshold_ties(self):
        receipt = fallback_policy([[.75] * 299, [], [.12] * 301, [.25] * 10])
        self.assertEqual(receipt['local_ranks'][0], 299)
        self.assertEqual(receipt['donors'], [0, 2])
        self.assertEqual(receipt['targeted_thresholds'], [None, .75, None, .75])
        self.assertEqual(receipt['conservative_thresholds'], [.75, .75, .5, .75])
        self.assertFalse(.75 > receipt['pooled_threshold'])
        self.assertEqual(receipt['communication']['total_bytes'], 4*8 + 2*256*8 + 2*8)
        json.dumps(receipt, allow_nan=False)

    def test_histogram_rounds_up_and_includes_saturated_score(self):
        receipt = fallback_policy([[.751] * 500, []], bins=8)
        self.assertEqual(receipt['pooled_threshold'], .875)
        self.assertEqual(receipt['conservative_thresholds'][0], .751)
        saturated = fallback_policy([[1.] * 299, []])
        self.assertEqual(saturated['pooled_threshold'], 1.)
        self.assertFalse(1. > saturated['targeted_thresholds'][1])

    def test_rank_is_minimal_and_no_histogram_needed_for_full_support(self):
        scores = np.linspace(0, 1, 1300)
        receipt = fallback_policy([scores])
        rank = receipt['local_ranks'][0]
        self.assertGreaterEqual(binom.sf(len(scores) - rank, len(scores), .01), .95)
        self.assertLess(binom.sf(len(scores) - (rank - 1), len(scores), .01), .95)
        self.assertEqual(receipt['conservative_thresholds'], [scores[rank - 1]])
        self.assertEqual(receipt['targeted_thresholds'], [None])
        self.assertIsNone(receipt['pooled_threshold'])
        self.assertEqual(receipt['communication']['histogram_upload_bytes'], 0)

    def test_invalid_scores_or_settings_raise(self):
        for clients in ([], [[np.nan]], [[-1]], [[1.2]], [np.ones((2, 2))]):
            with self.subTest(clients=clients), self.assertRaises(ValueError):
                fallback_policy(clients)
        for settings in ({'target': 0}, {'confidence': 1}, {'bins': True}, {'bins': 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                fallback_policy([[.5]], **settings)
