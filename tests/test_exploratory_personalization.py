import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import exploratory_personalization as pilot


class PersonalizationPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name).resolve()
        names = ['Benign', 'Worms', 'Backdoor', 'Analysis']
        rng = np.random.default_rng(43)
        parts = {}
        for role in ('train', 'cal', 'val'):
            labels = np.tile(np.arange(len(names)), 80)
            features = rng.normal(size=(len(labels), 4)).astype(np.float32)
            parts[role] = (features, labels)
        parts['test'] = (rng.normal(size=(3, 4)).astype(np.float32), np.zeros(3, dtype=np.int64))
        cls.toy = SimpleNamespace(names=names, parts=parts, audit={
            'source_files_sha256': {}, 'source_identity_sha256_by_role': {k: k for k in parts},
            'exact_feature_audit': {'cross_role_exact_overlap': {}},
        })
        validate = pilot._validate

        def check_lock_before_scoring(*args):
            cls.lock_at_validation = json.loads((cls.out / 'cal_lock.json').read_text(encoding='utf-8'))
            return validate(*args)

        with patch.object(pilot, 'load_revision_data', return_value=cls.toy), \
                patch.object(pilot, '_validate', side_effect=check_lock_before_scoring), redirect_stdout(io.StringIO()):
            cls.receipt = pilot.run(cls.out, cls.out, 'cpu')

    def rows(self, name):
        with (self.out / name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_inherited_policy_uses_exact_global_cutoffs_and_personal_weights(self):
        thresholds = self.lock_at_validation['thresholds']
        hashes = self.lock_at_validation['frozen_tensors_sha256']
        self.assertEqual(thresholds[pilot.INHERITED], thresholds[pilot.GLOBAL])
        self.assertEqual(hashes[pilot.INHERITED], hashes[pilot.PERSONAL])
        self.assertEqual(len(set(hashes[pilot.GLOBAL])), 1)
        self.assertTrue(all(a != b for a, b in zip(hashes[pilot.PERSONAL], hashes[pilot.GLOBAL], strict=True)))
        self.assertEqual(len(self.receipt['modes']), 7)
        self.assertFalse(self.receipt['test_scored'])
        self.assertEqual({int(row['rows']) for row in self.rows('summary.csv')}, {320})

    def test_training_budget_and_logical_exchange(self):
        training = self.rows('training.csv')
        for client in range(pilot.CLIENTS):
            rows = [r for r in training if int(r['client']) == client]
            def visits(family):
                return sum(int(r['row_visits']) for r in rows if r['family'] == family)
            n = int(rows[0]['train_rows'])
            self.assertEqual(visits('local_private'), 7 * n)
            self.assertEqual(visits('local_common'), 7 * n)
            self.assertEqual(visits('fedavg'), 5 * n)
            self.assertEqual(visits('personalization'), 2 * n)
        costs = {r['mode']: r for r in self.rows('communication.csv')}
        self.assertEqual(int(costs['local_private_7']['pooled_preprocessing_sample_feature_bytes']), 0)
        self.assertGreater(int(costs['local_common_7']['pooled_preprocessing_sample_feature_bytes']), 0)
        self.assertEqual(int(costs['local_common_7']['logical_model_bytes_schedule']), 0)
        for mode in (pilot.GLOBAL, pilot.PERSONAL, pilot.INHERITED):
            model_bytes = int(costs[mode]['model_bytes'])
            self.assertEqual(int(costs[mode]['logical_model_bytes_schedule']), 3 * 2 * pilot.CLIENTS * model_bytes)

    def test_explicit_seed_controls_roster_training_calibration_and_reports(self):
        with patch.object(pilot, 'load_revision_data', return_value=self.toy), redirect_stdout(io.StringIO()):
            repeat = self.out / 'explicit42'
            pilot.run(self.out, repeat, 'cpu', seed=42)
            for name in ('data_audit.json', 'cal_lock.json', 'summary.csv', 'by_client.csv', 'per_class.csv', 'contrasts.csv'):
                self.assertEqual((self.out / name).read_bytes(), (repeat / name).read_bytes(), name)
            other = self.out / 'explicit43'
            receipt = pilot.run(self.out, other, 'cpu', seed=43)
        self.assertEqual(receipt['seed'], 43)
        plan = json.loads((other / 'plan.json').read_text(encoding='utf-8'))
        self.assertEqual((plan['seed'], plan['configuration']['seed']), (43, 43))
        audits = [json.loads((d / 'data_audit.json').read_text(encoding='utf-8')) for d in (self.out, other)]
        self.assertNotEqual(audits[0]['roster_sha256'], audits[1]['roster_sha256'])
        self.assertEqual(audits[0]['role_identity_hashes'], audits[1]['role_identity_hashes'])
        other_lock = json.loads((other / 'cal_lock.json').read_text(encoding='utf-8'))
        self.assertNotEqual(self.lock_at_validation['frozen_tensors_sha256'], other_lock['frozen_tensors_sha256'])
        for name in ('summary.csv', 'contrasts.csv'):
            with (other / name).open(encoding='utf-8-sig', newline='') as stream:
                self.assertEqual({int(r['seed']) for r in csv.DictReader(stream)}, {43})

    def test_invalid_seed_is_rejected_before_output_is_created(self):
        invalid_output = self.out / 'invalid'
        for seed in (-1, 2**32, True, 42.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, 'seed'):
                pilot.run(self.out, invalid_output, 'cpu', seed=seed)
        self.assertFalse(invalid_output.exists())

    def test_test_scoring_preserves_frozen_models_cutoffs_and_validation(self):
        out = self.out / 'with_test'
        with patch.object(pilot, 'load_revision_data', return_value=self.toy), redirect_stdout(io.StringIO()):
            receipt = pilot.run(self.out, out, 'cpu', include_test=True)
        for name in ('data_audit.json', 'cal_lock.json', 'summary.csv', 'by_client.csv', 'per_class.csv', 'contrasts.csv'):
            self.assertEqual((self.out / name).read_bytes(), (out / name).read_bytes(), name)
        self.assertTrue(receipt['test_scored'])
        self.assertEqual(receipt['scored_roles'], ['val', 'test'])
        self.assertEqual(set(receipt['artifacts']), set(pilot.FILES + pilot.TEST_FILES))
        test_audit = json.loads((out / 'test_audit.json').read_text(encoding='utf-8'))
        self.assertEqual(test_audit['client_rows'], [1, 1, 1, 0, 0])
        self.assertEqual(test_audit['cal_lock_sha256'], receipt['artifacts']['cal_lock.json'])
        with (out / 'summary_test.csv').open(encoding='utf-8', newline='') as stream:
            for r in csv.DictReader(stream):
                self.assertEqual((r['dataset'], r['role'], r['rows']), (pilot.DATASET, 'test', '3'))
                self.assertEqual((r['macro_f1'], r['fnr']), ('', ''))
        with (out / 'confusion_test.csv').open(encoding='utf-8', newline='') as stream:
            counts = list(csv.DictReader(stream))
        for mode in receipt['modes']:
            self.assertEqual(sum(int(r['count']) for r in counts if r['mode'] == mode), 3)

    def test_supported_datasets_use_same_training_configuration(self):
        expected = json.loads((self.out / 'plan.json').read_text(encoding='utf-8'))['configuration']
        names = ['Benign', 'Attack 1', 'Attack 2', 'Attack 3']
        data = SimpleNamespace(names=names, parts=self.toy.parts, audit=self.toy.audit)
        for dataset in ('CIC-IoV-2024', 'Car-Hacking', 'CIC-IDS-2017'):
            out = self.out / dataset
            with self.subTest(dataset=dataset), patch.object(pilot, 'load_revision_data', return_value=data) as load, \
                    redirect_stdout(io.StringIO()):
                pilot.run(self.out, out, 'cpu', dataset=dataset, include_test=True)
                load.assert_called_once_with(dataset, self.out / 'dataset', split_protocol='grouped')
                cfg = json.loads((out / 'plan.json').read_text(encoding='utf-8'))['configuration']
                self.assertEqual(cfg, {**expected, 'dataset': dataset})

    def test_single_group_calibration_keeps_each_group_whole(self):
        x, y = np.zeros((20, 2), dtype=np.float32), np.ones(20, dtype=np.int64)
        roster = [{'cal': rows} for rows in np.array_split(np.arange(len(y)), pilot.CLIENTS)]
        splits, audit = pilot._split_cal({'cal': (x, y)}, roster, .5, 42)
        self.assertEqual(audit['global_exact_feature_overlap'], 0)
        for (fit, hold), client in zip(splits, audit['clients'], strict=True):
            self.assertEqual((len(fit), len(hold), client['holdout_benign_rows']), (0, 4, 0))
        probabilities = np.tile([0.25, 0.75], (len(y), 1))
        threshold, guard = pilot.core.empirical_alarm_threshold(probabilities, y, insufficient_policy='disable')
        self.assertEqual(threshold, 1.0)
        self.assertTrue(guard['alert_gate_disabled_for_support'])


if __name__ == '__main__':
    unittest.main()
