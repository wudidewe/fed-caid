"""Run the primary reviewer checks on small CPU fixtures without provider data."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from experiments.fresh_forest import external, heads, report, training


def fixture():
    rng = np.random.default_rng(42)
    train, cal = [], []
    for attack in (1, 2, 2):
        for parts, size in ((train, 72), (cal, 42)):
            labels = np.where(np.arange(size) % 2, attack, 0)
            raw = rng.normal(size=(size, 4)).astype('float32')
            raw[:, 0] += labels * 3
            parts.append((raw, labels))
    evaluation, routes = {}, {}
    for role in ('val', 'test'):
        x = rng.normal(size=(18, 4)).astype('float32')
        y = np.arange(len(x)) % 3
        x[:, 0] = y * 3
        uniform = np.array_split(np.arange(len(y)), 3)
        evaluation[role] = x, y
        routes[role] = {'uniform': uniform, 'label_skew': uniform[1:] + uniform[:1]}
    return SimpleNamespace(train=train, cal=cal, evaluation=evaluation, routes=routes,
                           audit={}, names=['BENIGN', 'attack A', 'attack B'])


class ReviewerPrimaryTests(unittest.TestCase):
    def setUp(self):
        self.case = Path(self.enterContext(TemporaryDirectory()))

    def test_dual_head_training_and_private_control_from_fresh_inputs(self):
        data = fixture()
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with patch.object(training, 'load_case_data', return_value=data), redirect_stdout(StringIO()):
            _, fitted, locks, args = training.fit_case(self.case, 'CIC-UNSW-NB15', 42, 'cpu', self.case)
        trees = heads.fit_heads(data, fitted, args, self.case)
        parameters = heads.select_gammas(data, fitted, locks, args, trees, self.case)
        prediction, scores = heads.predict_role(data, fitted, locks, args, trees, parameters, 'test')
        self.assertEqual([tree.n_estimators for tree in trees.shared], [128] * 3)
        self.assertTrue(all(tree.class_weight is None for tree in trees.shared))
        self.assertEqual(trees.counts.tolist(), [[36, 0], [0, 36], [0, 36]])
        np.testing.assert_allclose(heads._priors(trees, 0)['shared'], [1 / 3, 2 / 3])
        np.testing.assert_array_equal(heads._priors(trees, 0)['private'], [1, 0])
        for route, methods in prediction.items():
            self.assertEqual(set(methods), set(heads.MODES))
            self.assertTrue(np.isfinite(scores[route]['matched']).all())
            np.testing.assert_array_equal(methods['matched_local_forest'] > 0, methods['shared_forest'] > 0)
        communication = pd.read_csv(self.case / 'communication.csv').set_index('mode')
        for field in ('logical_model_bytes_schedule', 'shared_transform_and_ple_distribution_bytes',
                      'pooled_preprocessing_sample_feature_bytes'):
            self.assertEqual(communication.loc[heads.PRIVATE, field], 0)
        self.assertEqual(communication.loc[heads.GLOBAL, 'communication_rounds'], 3)
        self.assertGreater(communication.loc[heads.GLOBAL, 'logical_model_bytes_schedule'], 0)

    def test_sharing_changes_subtype_while_preserving_the_alarm_on_both_routes(self):
        data = fixture()
        args = SimpleNamespace(seed=42)
        states = {key: [(None, np.asarray)] * 3 for key in (heads.GLOBAL, heads.PERSONAL, heads.PRIVATE)}
        locks = {'global': [.5] * 3, heads.PRIVATE: [.5] * 3,
                 'policy': {'low_support': [False] * 3, 'targeted_thresholds': [.5] * 3}}
        trees = heads.fit_heads(data, states, args, self.case)
        parameters = dict.fromkeys(heads.FAMILIES, [0.] * 3)

        def detector(state, raw, args, classes):
            alarm = np.where(raw[:, 0] > 0, .9, .1)
            return np.column_stack((1 - alarm, alarm / 2, alarm / 2))

        with patch.object(heads, '_predict_state', side_effect=detector):
            sets, _ = heads.predict_role(data, states, locks, args, trees, parameters, 'test')
        alert = data.evaluation['test'][0][:, 0] > 0
        for route, result in sets.items():
            expected_local = np.zeros(len(alert), dtype=int)
            for receiver, pos in enumerate(data.routes['test'][route]):
                expected_local[pos] = np.where(alert[pos], (1, 2, 2)[receiver], 0)
            np.testing.assert_array_equal(result['shared_forest'], np.where(alert, 2, 0))
            np.testing.assert_array_equal(result['matched_local_forest'], expected_local)
            self.assertTrue(np.any(result['shared_forest'] != expected_local))
        self.assertFalse(np.array_equal(sets['uniform']['matched_local_forest'],
                                       sets['label_skew']['matched_local_forest']))

    def test_gamma_is_chosen_on_validation_alone_and_uses_the_smallest_tied_value(self):
        # A 9:1 TRAIN prior changes the ambiguous attack from A to B at gamma=0.10.
        trees = heads.Heads([], [], np.array([[9, 1]]), [])
        raw = np.arange(3)[:, None]
        truth = np.array([0, 1, 2])
        data = SimpleNamespace(names=['BENIGN', 'A', 'B'], evaluation={'val': (raw, truth)},
                               routes={'val': {'uniform': [np.arange(3)]}})
        active = raw.ravel() > 0
        base = active.astype(int)
        batch = (dict.fromkeys(heads.FAMILIES, active), dict.fromkeys(('matched', 'private', 'global'), active),
                 dict.fromkeys(heads.FAMILIES, base), dict.fromkeys(heads.FAMILIES, np.array([[.98, .02], [.55, .45]])), base)
        with patch.object(heads, '_batch', return_value=batch):
            first = heads.select_gammas(data, None, None, None, trees, self.case)
            data.evaluation['test'] = (raw[::-1], truth[::-1])
            second = heads.select_gammas(data, None, None, None, trees, self.case)
            data.evaluation['val'] = raw, np.array([0, 1, 1])
            changed = heads.select_gammas(data, None, None, None, trees, self.case)
        self.assertEqual(first, {key: [.10] for key in heads.FAMILIES})
        self.assertEqual(second, first)
        self.assertEqual(changed, {key: [0.] for key in heads.FAMILIES})

    def test_grouped_overlap_and_conflicting_duplicate_labels(self):
        from src.revision_data import _audit_exact_inputs, unique_positions
        x = np.array([2, 3, 3, 4, 4, 5], dtype='float32')[:, None]
        y = np.array([0, 1, 1, 1, 2, 2])
        unique, conflicts = unique_positions(x, y)
        self.assertEqual(set(unique), {0, 1, 5})
        self.assertEqual(conflicts, 1)
        parts = {role: (np.array([[v]], dtype='float32'), np.array([0]))
                 for role, v in [('train', 6), ('cal', 7), ('val', 8)]}
        parts['test'] = x, y
        clean, _ = _audit_exact_inputs(parts, ['BENIGN', 'A', 'B'], chunk_size=2)
        self.assertTrue(all(pair['unique_shared_inputs'] == 0 for pair in clean['cross_role_exact_overlap'].values()))
        parts['train'][0][0, 0] = 3
        contaminated, _ = _audit_exact_inputs(parts, ['BENIGN', 'A', 'B'], chunk_size=2)
        self.assertEqual(contaminated['cross_role_exact_overlap']['train:test']['test_rows'], 2)

    def test_native_catboost_uses_only_the_receiving_clients_model(self):
        from catboost import CatBoostClassifier
        data = fixture()
        for i in (1, 2):
            x, _ = data.train[i]
            data.train[i] = x, np.full(len(x), i)
        with redirect_stdout(StringIO()):
            results = external.fit_predict_external(data, 42, 'cpu', self.case)
        out = self.case / 'local_catboost'
        receipt = json.loads((out / 'fit.json').read_text())
        self.assertEqual(receipt['exchanged_bytes'], 0)
        self.assertEqual([r['observed_train_classes'] for r in receipt['clients']], [[0, 1], [1], [2]])
        native = CatBoostClassifier().load_model(str(out / 'client_0.cbm'))
        raw = data.evaluation['test'][0]
        for route, pos in data.routes['test'].items():
            np.testing.assert_array_equal(results[route][pos[0]], native.predict(raw[pos[0]]).ravel())
            for receiver in (1, 2):
                np.testing.assert_array_equal(results[route][pos[receiver]], receiver)

    def test_later_day_primary_data_rejects_an_exact_repeat_of_earlier_traffic(self):
        stamps = ['22/01/2015 01:00:00 AM', '17/02/2015 01:00:00 AM',
                  '17/02/2015 11:00:00 PM', '18/02/2015 01:00:00 AM']
        rows = [(stamp, window * 100 + n, ('BENIGN', 'ATTACK')[n % 2])
                for window, stamp in enumerate(stamps) for n in range(24)]
        rows.append((stamps[-1], 1, 'ATTACK'))
        raw = self.case / 'CICFlowMeter_out.csv'
        raw.write_text('Timestamp,f,Label\n' + ''.join(f'{stamp},{f},{label}\n' for stamp, f, label in rows),
                       encoding='utf-8')
        spec = {'name': 'CIC-UNSW-NB15', 'class_names': ['BENIGN', 'ATTACK'], 'feature_names': ['f'],
                'encoding': 'utf-8', 'label_column': 'Label', 'pipeline': None,
                'source_class_counts': [48, 49], 'recipe_sha256': 'fixture',
                'source_files': [{'filename': raw.name, 'path': raw, 'bytes': raw.stat().st_size,
                                  'sha256': sha256(raw.read_bytes()).hexdigest(), 'csv_data_rows': len(rows)}]}
        with patch('src.revision_temporal.check_raw_sources', return_value=spec):
            data = training.load_case_data(self.case, 'CIC-UNSW-NB15', 42, 'temporal')
        self.assertEqual((data.audit['clients'], data.audit['alpha']), (3, .8))
        self.assertEqual(data.audit['split_protocol'], 'temporal_purged')
        self.assertEqual(data.features, ['f'])
        np.testing.assert_array_equal(data.evaluation['test'][0].ravel(), np.arange(300, 324))
        for rosters in data.routes['test'].values():
            np.testing.assert_array_equal(np.sort(np.concatenate(rosters)), np.arange(24))

    def test_paired_intervals_use_seeds_and_temporal_singleton_has_no_interval(self):
        truth = np.array([0, 1, 2, 1, 2])
        for protocol, seeds in (('grouped', range(42, 47)), ('temporal_purged', (42,))):
            for seed in seeds:
                local = truth.copy()
                attacked = slice(1, 1 + seed - 42)
                local[attacked] = 3 - local[attacked]
                report.record_predictions(self.case / protocol / str(seed), 'fixture', seed, protocol, 'uniform',
                                          truth, np.zeros(5), np.arange(5), ['BENIGN', 'A', 'B'],
                                          {'shared_forest': truth, 'matched_local_forest': local})
        out = report.summarize(self.case)
        pairs = pd.read_csv(out / 'paired_intervals.csv').query("metric == 'accuracy' and view == 'all'")
        grouped = pairs.query("protocol == 'grouped'").set_index('cohort')
        self.assertEqual(grouped.n.to_dict(), {'seeds_42_46': 5, 'seeds_43_46': 4})
        avg = grouped.loc['seeds_42_46']
        radius = t.ppf(.975, 4) * np.std([0, 20, 40, 60, 80], ddof=1) / np.sqrt(5)
        np.testing.assert_allclose([avg.mean_pp, avg.ci95_low_pp, avg.ci95_high_pp], [40, 40 - radius, 40 + radius])
        temporal = pairs.query("protocol == 'temporal_purged'").iloc[0]
        self.assertEqual(temporal.n, 1)
        self.assertTrue(pd.isna(temporal.ci95_low_pp) and pd.isna(temporal.ci95_high_pp))


if __name__ == '__main__':
    unittest.main()
