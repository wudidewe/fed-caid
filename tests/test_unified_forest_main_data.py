"""Check the primary TEST assignment, secondary routing, and coverage of repeated rows."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.experiment_config import DATASET_PARAMETERS
from src.exploratory_personalization import ALPHA, CLIENTS, _split_cal
from src.revision_run import allocate_clients
from src.unified_forest_main_data import load_main_data


def grouped_fixture(reverse_test_labels=False):
    names = ['BENIGN', 'a', 'b']
    parts = {}
    for index, role in enumerate(('train', 'cal', 'val', 'test')):
        positions = np.arange(180 + index)
        # Record 0 and 1 have the same feature row within each role.
        x = (1000 * index + np.maximum(1, positions)).astype('f4')[:, None]
        y = positions % len(names)
        if role == 'test' and reverse_test_labels:
            y = y[::-1]
        parts[role] = (x, y)
    audit = {
        'split_protocol': 'grouped', 'evaluation_scope': 'grouped', 'external_captures': False,
        'source_recipe_sha256': 'recipe', 'source_files_sha256': {}, 'source_identity_sha256_by_role': {},
        'role_rows': {role: len(y) for role, (_, y) in parts.items()},
        'role_class_support': {role: dict(zip(names, np.bincount(y).tolist())) for role, (_, y) in parts.items()},
        'exact_feature_audit': {'cross_role_exact_overlap': {'train:test': {'unique_shared_inputs': 0}},
                                'within_role_repeats': {}},
    }
    return SimpleNamespace(parts=parts, names=names, features=['id'], audit=audit)


class ForestMainDataTests(unittest.TestCase):
    dataset = 'CIC-UNSW-NB15'

    def load(self, data):
        with patch('src.unified_forest_main_data.load_revision_data', return_value=data) as source:
            result = load_main_data(Path('root'), self.dataset, 42)
        source.assert_called_once_with(self.dataset, Path('root') / 'dataset', split_protocol='grouped')
        return result

    def test_canonical_training_calibration_and_evaluation_allocations(self):
        data = grouped_fixture()
        result = self.load(data)
        rosters, _ = allocate_clients(data.parts, len(data.names), CLIENTS, ALPHA, 42)
        splits, _ = _split_cal(data.parts, rosters, DATASET_PARAMETERS[self.dataset]['cal_fit_fraction'], 42)
        for i, roster in enumerate(rosters):
            np.testing.assert_array_equal(result.train[i][0], data.parts['train'][0][roster['train']])
            np.testing.assert_array_equal(result.cal[i][0], data.parts['cal'][0][roster['cal'][splits[i][1]]])
            np.testing.assert_array_equal(result.routes['val']['label_skew'][i], roster['val'])
            np.testing.assert_array_equal(result.routes['test']['uniform'][i], roster['test'])
        for role in ('val', 'test'):
            self.assertIs(result.evaluation[role], data.parts[role])
            for clients in result.routes[role].values():
                np.testing.assert_array_equal(np.sort(np.concatenate(clients)), np.arange(len(data.parts[role][1])))
            self.assertLessEqual(np.ptp([len(rows) for rows in result.routes[role]['uniform']]), 1)

    def test_relabelled_test_only_changes_retrospective_route(self):
        a, b = self.load(grouped_fixture()), self.load(grouped_fixture(reverse_test_labels=True))
        for name in ('train_client_positions_sha256', 'cal_holdout_client_positions_sha256', 'calibration_split'):
            self.assertEqual(a.audit[name], b.audit[name])
        self.assertEqual(a.audit['routing']['val'], b.audit['routing']['val'])
        self.assertEqual(a.audit['routing']['test']['uniform'], b.audit['routing']['test']['uniform'])
        self.assertNotEqual(a.audit['routing']['test']['label_skew'], b.audit['routing']['test']['label_skew'])


if __name__ == '__main__':
    unittest.main()
