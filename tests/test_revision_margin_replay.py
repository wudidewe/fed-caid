"""Check that margin reporting uses verified VAL labels and can resume an interrupted replay."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import revision_margin_replay as margin
from src.revision_cal_diagnostics import fit_saturation


class MarginReplayTests(unittest.TestCase):
    def test_saturation_reports_missing_attack_support_as_undefined_and_excludes_holdout(self):
        node = SimpleNamespace(cal_probabilities=np.array([[1., 0.], [0., 1.]]), cal_labels=np.array([0, 1]),
                               cal_split=(np.array([0]), np.array([1])))
        rows = fit_saturation(node)
        self.assertEqual([r['rows'] for r in rows], [1, 1, 0])
        self.assertEqual([r['saturated_fraction'] for r in rows], [1., 1., None])
        node.cal_split = np.array([0]), np.array([0])
        with self.assertRaisesRegex(ValueError, 'partition'):
            fit_saturation(node)

    def test_real_scoring_rules_use_client_val_order_and_reject_a_changed_gate(self):
        data = SimpleNamespace(parts={'val': (None, np.array([0, 2, 1]))})
        settings = {'portable_detector': 'binary_swa', 'train_sampling': 'all_rows', 'test_evaluated': False,
                    'rounds': 1, 'secure_scale': 1000000, 'clip': 0.1, 'adapter_epochs': 10,
                    'cal_split_audit': {'assignment_sha256': 'cal', 'clients': [{'fit_class_counts': [1, 1, 0]}]}}
        modes = margin.reserved.MODES
        public_round = {'round': 1, 'mode': 'full', 'roster_size': 1, 'fixed_point_scale': 1000000,
                        'clip': .1, 'all_clients_accepted': True, 'mean_update_l2': 0., 'global_adapter_change_l2': 0.}
        private_round = {'round': 1, 'mode': 'full', 'clients_clipped': 0, 'clients_with_zero_encoded_delta': 1,
                         'clients_with_exact_zero_delta': 1, 'max_initial_gradient_l2': 0., 'max_local_delta_l2': 0.,
                         'max_quantization_l2_error': 0., 'mean_nonzero_coordinate_fraction': 0.,
                         'local_projection_steps': 0, 'outcome': 'all_local_deltas_exactly_zero',
                         'cal_fit_rows': 2, 'saturation_threshold': .999999, 'base_true_class_saturation_fraction': .5,
                         'secure_scale': 1000000}
        case = {'dataset': 'example', 'seed': 42, 'rounds': [public_round],
                'protocol': 'grouped', 'scenario': 'main', 'settings': settings, 'clients': 1,
                'partition_sha256': 'partition',
                'calibration': [{'client': 0, 'mode': modes[0], 'threshold': 0.5}],
                'evaluations': [{'role': 'val', 'mode': m, 'matrix': [], 'metrics': {}} for m in modes]}
        probs = np.array([[.01, .96, .03], [.98, .01, .01], [.01, .02, .97]])

        def capture(*args, portable_replay):
            branch = margin.reserved.core.hierarchical_decisions(probs, .5)
            predictions = {m: [branch['predicted']] for m in modes}
            node = SimpleNamespace(eval_probabilities=probs, measure_inference=None,
                                   cal_probabilities=np.array([[.01,.98,.01],[.9999995,.0000005,0.],[.01,.01,.98]]),
                                   cal_labels=np.array([1,0,2]), cal_split=(np.array([1,0]), np.array([2])))
            margin._write(Path(args[-1]) / 'adapter_diagnostics_private.json',
                          {'rounds': [public_round], 'private_rounds': [private_round]})
            for kind in ('local_only', 'full'):
                portable_replay.capture_vector(kind, 0, np.zeros(2))
            portable_replay.capture_development([{'val': np.array([2, 0, 1])}], [node], predictions,
                                               {'base_threshold': [branch['attack_score']]})
            return case

        expected = margin.reserved._reference_case(case)
        with TemporaryDirectory() as temp, patch.object(margin, '_run_case', side_effect=capture):
            measured = margin._measure_case(data, 'example', 42, None, expected, temp)
            rows = measured['score_margins']
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row['eligible_alarms'] == 2 and row['subtype_changes'] == 0 for row in rows))
            self.assertEqual([r['saturated_fraction'] for r in measured['cal_fit_saturation']], [.5, 1., 0.])
            self.assertEqual(measured['adapter_round_diagnostics'][0]['saturated_rows_all_classes'], 1)
            tampered = {'rounds': [public_round], 'private_rounds': [dict(private_round, cal_fit_rows=3)]}
            with self.assertRaisesRegex(ValueError, 'CAL count'):
                margin.observed_round_rows(case, tampered)
            tampered['rounds'] = [dict(public_round, mean_update_l2=.1)]
            with self.assertRaisesRegex(ValueError, 'Public aggregation receipts'):
                margin.observed_round_rows(case, tampered)
            with patch.object(margin, 'validation_margin_rows') as observe:
                with self.assertRaisesRegex(ValueError, 'thresholds failed'):
                    margin._measure_case(data, 'example', 42, None, {**expected, 'thresholds': [.6]}, temp)
                observe.assert_not_called()

    def test_resume_checks_reference_receipts_and_completed_artifact_hashes(self):
        dataset = margin.DATASETS[0]
        reference = {'datasets': {dataset: {'audit_sha256': margin.reserved._digest({}),
                                           'cases': {'42': {'x': 1}, '43': {'x': 2}}}}}
        seen = []

        def measure(data, name, seed, *args):
            seen.append(seed)
            if seen == [42, 43]:
                raise RuntimeError('interrupted')
            return {t: [{'dataset': name, 'seed': seed}]
                    for t in ('score_margins', 'cal_fit_saturation', 'adapter_round_diagnostics')}

        with TemporaryDirectory() as temp:
            base = Path(temp)
            reference_file = base / 'reference.json'
            margin._write(reference_file, reference)
            output = base / 'results'
            options = {'data_root': base / 'data', 'device': 'cpu', 'datasets': [dataset]}
            with patch.object(margin.reserved, 'REFERENCE', reference_file), \
                    patch.object(margin, 'SEEDS', (42, 43)), \
                    patch.object(margin.reserved, 'load_revision_data', return_value=SimpleNamespace(audit={})), \
                    patch.object(margin, '_measure_case', side_effect=measure):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    margin.run_margin_replay(output, **options)
                self.assertFalse((output / 'margin_complete.json').exists())
                receipt = margin.run_margin_replay(output, **options)
                self.assertEqual(seen, [42, 43, 43])
                self.assertEqual(receipt['cases'], 2)
                with (output / 'score_margins.csv').open(newline='', encoding='utf-8') as stream:
                    self.assertEqual([r['seed'] for r in csv.DictReader(stream)], ['42', '43'])
                self.assertEqual(margin.run_margin_replay(output, **options), receipt)
                (output / 'score_margins.csv').write_text('changed', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'artifacts changed'):
                    margin.run_margin_replay(output, **options)
