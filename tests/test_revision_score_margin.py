"""Check VAL subtype margin certificates against deployed scoring rules."""

import unittest

import numpy as np

from src.privacy_core import ClassScoreAdapter
from src.revision_adaptation import _fixed_alarm_labels
from src.revision_score_margin import validation_margin_rows
from src.utils import hierarchical_decisions


def _example(p, local, full, actual, cutoff=0.5):
    p = np.asarray(p, dtype=float)
    base = hierarchical_decisions(p, cutoff)['predicted']
    predictions = {'base_threshold': base}
    adapter = ClassScoreAdapter(p.shape[1])
    for mode, vector in (('fixed_base_local', local), ('fixed_base_full', full)):
        adapter.set_vector(vector)
        predictions[mode] = _fixed_alarm_labels(base, adapter.transform(p))
    return (p, np.asarray(actual, dtype=int), predictions, local, full)


def _rows(inputs):
    rows = validation_margin_rows(*inputs, dataset='synthetic', seed=42, client=0)
    return {(r['from_mode'], r['to_mode'], r['population']): r for r in rows}


class ValidationMargins(unittest.TestCase):
    def test_actual_flips_and_margin_denominators(self):
        # In class space this raises attack class 2 and lowers class 1.
        adapter = ClassScoreAdapter(3)
        shift = adapter.basis.numpy().T @ np.array([0.0, -0.8, 0.8])
        inputs = _example([[0.1, 0.5, 0.4], [0.1, 0.89, 0.01], [0.1, 0.45, 0.45],
                           [0.9, 0.05, 0.05]], np.zeros(2), shift, [2, 1, 0, 2])
        rows = _rows(inputs)
        self.assertEqual(len(rows), 6)
        row = rows['fixed_base_local', 'fixed_base_full', 'all_alarms']
        self.assertEqual((row['client_val_rows'], row['eligible_alarms']), (4, 3))
        self.assertEqual((row['near_ties'], row['subtype_changes'], row['corrected']), (1, 2, 1))
        self.assertEqual(row['above_fitted_bound'], 1)
        self.assertEqual(rows['fixed_base_local', 'fixed_base_full', 'true_attack_alarms']['subtype_changes'], 1)
        self.assertAlmostEqual(row['gap_median'], np.log(0.5 / 0.4))

    def test_local_to_full_uses_actual_vector_difference_and_starting_logits(self):
        adapter = ClassScoreAdapter(3)
        direction = adapter.basis.numpy().T @ np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)
        rows = _rows(_example([[0.1, 0.45, 0.45]], 2 * direction, -2 * direction, [1]))
        row = rows['fixed_base_local', 'fixed_base_full', 'all_alarms']
        self.assertAlmostEqual(row['fitted_bound'], 4 * np.sqrt(2.0))
        self.assertAlmostEqual(row['radius_bound'], 4 * np.sqrt(2.0))
        self.assertAlmostEqual(row['gap_mean'], 2 * np.sqrt(2.0))
        self.assertEqual((row['above_fitted_bound'], row['subtype_changes']), (0, 1))

    def test_floor_tie_can_change_the_base_label_even_for_zero_vector(self):
        rows = _rows(_example([[1 - 1e-13, 0, 1e-13]], [0, 0], [0, 0], [2], cutoff=0.0))
        row = rows['base_threshold', 'fixed_base_local', 'all_alarms']
        self.assertEqual((row['near_ties'], row['above_fitted_bound'], row['subtype_changes']), (1, 0, 1))

    def test_exact_bound_is_not_certified(self):
        adapter = ClassScoreAdapter(3)
        shift = adapter.basis.numpy().T @ np.array([0., -0.5, 0.5])
        first = 0.9 / (1 + np.exp(-1))
        rows = _rows(_example([[0.1, first, 0.9 - first]], [0., 0.], shift, [1]))
        row = rows['base_threshold', 'fixed_base_full', 'all_alarms']
        self.assertAlmostEqual(row['gap_mean'], row['fitted_bound'])
        self.assertEqual(row['above_fitted_bound'], 0)

    def test_empty_populations_and_absent_runner_up(self):
        rows = _rows(_example([[0.1, 0.9], [0.9, 0.1]], [0.0], [1.0], [0, 1]))
        row = rows['base_threshold', 'fixed_base_full', 'all_alarms']
        self.assertEqual((row['eligible_alarms'], row['margin_rows'], row['subtype_changes']), (1, 0, 0))
        self.assertIsNone(row['gap_mean'])
        empty = _rows(_example([[0.99, 0.005, 0.005]], [0., 0.], [0., 0.], [1]))
        self.assertTrue(all(r['eligible_alarms'] == 0 and r['gap_median'] is None for r in empty.values()))

    def test_reject_changed_alarm_or_unmatched_predictions(self):
        for changed, message in ((0, 'same recorded alarm'), (2, 'do not match')):
            values = _example([[0.1, 0.8, 0.1]], [0., 0.], [0., 0.], [1])
            values[2]['fixed_base_full'][0] = changed
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, message):
                _rows(values)
