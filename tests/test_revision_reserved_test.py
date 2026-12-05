"""Regression checks for the predeclared development replay and held out scoring rules."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import revision_reserved_test as reserved
from src.experiment_config import DATASETS
from src.revision_run import SEEDS


class ReservedTestProtocol(unittest.TestCase):
    def setUp(self):
        self.reference = reserved._read(reserved.REFERENCE)
        self.expected = self.reference['datasets'][DATASETS[0]]['cases'][str(SEEDS[0])]

    def test_packaged_reference_contains_all_twenty_primary_cases(self):
        self.assertEqual(set(self.reference['datasets']), set(DATASETS))
        self.assertEqual(len(self.reference['archive_receipt_sha256']), 64)
        for dataset in self.reference['datasets'].values():
            self.assertEqual(set(dataset['cases']), set(map(str, SEEDS)))
            for case in dataset['cases'].values():
                self.assertEqual(set(case['val_confusion_sha256']), set(reserved.MODES))
                self.assertEqual(len(case['thresholds']), 3)

    def test_replay_rejects_mismatched_inputs_before_test_inference(self):
        # A failed development validation must never run the TEST predictor.
        actual = copy.deepcopy(self.expected)
        actual['thresholds'][0] += 0.002
        with TemporaryDirectory() as tmp, patch.object(reserved, '_run_case', return_value=object()), \
                patch.object(reserved, '_reference_case', return_value=actual), \
                patch.object(reserved, '_test_rows') as test_observer:
            with self.assertRaisesRegex(ValueError, 'thresholds failed replay'):
                reserved._case(None, DATASETS[0], 42, SimpleNamespace(), Path(tmp), self.expected)
            test_observer.assert_not_called()

    def test_changed_partition_confusion_or_metric_rejects_replay(self):
        for key in ('settings_sha256', 'partition_sha256', 'cal_split_sha256', 'val_confusion_sha256'):
            with self.subTest(key=key):
                candidate = {**self.expected, key: 'different'}
                with self.assertRaisesRegex(ValueError, 'VAL replay failed'):
                    reserved._verify_replay(self.expected, candidate)
        candidate = copy.deepcopy(self.expected)
        candidate['val_metrics'][reserved.MODES[0]]['macro_f1'] = None
        with self.assertRaisesRegex(ValueError, 'macro_f1'):
            reserved._verify_replay(self.expected, candidate)
        reserved._verify_replay(self.expected, copy.deepcopy(self.expected))

    def test_equal_confusions_can_have_nonzero_paired_subtype_changes(self):
        arrays = {'actual': np.array([1, 1, 0, 0]), 'alarm_probability': np.array([.95, .94, .1, .1]),
                  reserved.MODES[0]: np.array([1, 2, 0, 0]), reserved.MODES[1]: np.array([2, 1, 0, 0]),
                  reserved.MODES[2]: np.array([2, 1, 0, 0])}
        rows, changes = reserved._measure('val', arrays, slice(None), ['BENIGN', 'a', 'b'])
        self.assertEqual(rows[0]['matrix'], rows[1]['matrix'])
        self.assertEqual([c['subtype_changes'] for c in changes], [2, 0, 2])
        self.assertTrue(all(c['alarm_changes'] == 0 for c in changes))
        rows, _ = reserved._measure('test_unique_unseen', arrays, np.array([True, False, False, False]),
                                    ['BENIGN', 'a', 'b'])
        self.assertEqual(rows[0]['metrics']['rows'], 1)
        self.assertIsNone(rows[0]['metrics']['macro_f1'])

    def test_changed_binary_alarm_is_rejected(self):
        arrays = {'actual': np.array([1, 0]), 'alarm_probability': np.array([.9, .1]),
                  **{mode: np.array([1, 0]) for mode in reserved.MODES}}
        arrays[reserved.MODES[1]][0] = 0
        with self.assertRaisesRegex(RuntimeError, 'changed the fixed binary alarm'):
            reserved._measure('test', arrays, slice(None), ['BENIGN', 'a'])


if __name__ == '__main__':
    unittest.main()
