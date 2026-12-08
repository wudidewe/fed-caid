"""Verify the boundary between fitting on earlier records and scoring later traffic."""

import csv
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src import revision_reserved_test as reserved
from src import revision_temporal_dual as temporal
from src.revision_data import RevisionDataset
from src.revision_run import _parser, _synthetic, allocate_clients, grouped_validation_arguments


def synthetic_cli(folder):
    options = grouped_validation_arguments(
        folder, folder / 'inputs', 'cpu', ['CIC-UNSW-NB15'], [42], smoke=True,
    )
    return _parser().parse_args([
        *options, '--portable-detector', 'binary_swa', '--threshold-insufficient-policy', 'disable',
    ])


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def synthetic_dataset():
    toy = _synthetic('CIC-UNSW-NB15', 'temporal')
    return RevisionDataset(toy.parts, toy.names, toy.features, toy.audit, toy.test_unseen_mask)


class TemporalDualProtocol(unittest.TestCase):
    def test_test_rows_are_invisible_to_fitting_and_follow_a_locked_cal_gate(self):
        with TemporaryDirectory() as raw, ExitStack() as stack:
            inputs, output = Path(raw) / 'inputs', Path(raw) / 'output'
            folder = output / 'seed_42'
            data = synthetic_dataset()
            fit_case, score_test = temporal._run_case, temporal._test_rows
            checks = []
            used_thresholds = []

            def fit(development, name, protocol, scenario, seed, clients, alpha, cli, scratch, *, portable_replay):
                self.assertIsNot(development, data)
                for role in ('train', 'cal', 'val'):
                    for actual, expected in zip(development.parts[role], data.parts[role], strict=True):
                        np.testing.assert_array_equal(actual, expected)
                for arr in development.parts['test']:
                    self.assertEqual(len(arr), 0)
                    self.assertIsNone(arr.base)
                self.assertEqual(len(development.test_unseen_mask), 0)
                self.assertFalse(development.audit)
                self.assertTrue(cli.development_only)
                case = fit_case(development, name, protocol, scenario, seed, clients, alpha, cli, scratch,
                                portable_replay=portable_replay)
                local = sorted((r for r in case['calibration'] if r['mode'] == 'base_threshold'),
                               key=lambda r: r['client'])
                used_thresholds.extend(r['threshold'] for r in local)
                checks.append('fit')
                return case

            def score(actual_data, roster, replay, cutoffs, batch_size):
                self.assertEqual(checks, ['fit'])
                self.assertFalse(folder.exists())
                staged_lock, = output.glob('.seed_42_attempt_*/seed_42/temporal_lock.json')
                self.assertEqual(tuple(cutoffs), tuple(used_thresholds))
                lock = json.loads(staged_lock.read_text(encoding='utf-8'))
                self.assertEqual(lock['thresholds'], used_thresholds)
                self.assertEqual(lock['threshold_source'], 'earlier CAL holdout')
                self.assertFalse(lock['test_open_for_model_selection'])
                self.assertEqual(len(lock['fitted_clients']), len(roster))
                self.assertFalse((staged_lock.parent / 'case.complete.json').exists())
                self.assertIs(actual_data, data)
                self.assertEqual(sum(len(c['test']) for c in roster), len(data.parts['test'][1]))
                x_late, y_late = data.parts['test']
                changed = {**data.parts, 'test': (x_late, np.zeros_like(y_late))}
                expected, _ = allocate_clients(changed, len(data.names), len(roster), 0.8, 42)
                for original, relabeled in zip(roster, expected, strict=True):
                    np.testing.assert_array_equal(original['test'], relabeled['test'])
                values = score_test(actual_data, roster, replay, cutoffs, batch_size)
                base = values[reserved.MODES[0]] > 0
                for mode in reserved.MODES[1:]:
                    np.testing.assert_array_equal(values[mode] > 0, base)
                checks.append('test')
                return values

            # Use the ordinary entry point and fitting code with a tiny CPU fixture.
            # Schema/identity checks for the real NB15 archive have separate tests.
            def smoke_parser():
                parser = _parser()
                parser.set_defaults(smoke=True)
                return parser

            stack.enter_context(patch.object(temporal, 'SEEDS', (42,)))
            stack.enter_context(patch.object(temporal, '_parser', side_effect=smoke_parser))
            load = stack.enter_context(patch.object(temporal, 'load_temporal_data', return_value=data))
            stack.enter_context(patch.object(temporal, 'verify_reference_audit'))
            stack.enter_context(patch.object(temporal, 'compare_reference', return_value=[{'synthetic': True}]))
            stack.enter_context(patch.object(temporal, 'reference_summary', return_value=[{'synthetic': True}]))
            fit_hook = stack.enter_context(patch.object(temporal, '_run_case', side_effect=fit))
            stack.enter_context(patch.object(temporal, '_test_rows', side_effect=score))
            stack.enter_context(patch.object(temporal, 'verify_reference_roster'))
            result = temporal.run_temporal_dual(output, data_root=inputs, device='cpu')
            self.assertEqual(checks, ['fit', 'test'])
            self.assertEqual(result['cases'], 1)
            load.assert_called_once_with(inputs.resolve(), purge_exact=True)
            recorded = read_csv(output / 'decision_changes.csv')
            self.assertEqual(len(recorded), 9)
            self.assertEqual({r['role'] for r in recorded}, {'val', 'test', 'test_unique_unseen'})
            self.assertTrue(all(int(row['alarm_changes']) == 0 for row in recorded))
            self.assertEqual(temporal.run_temporal_dual(output, data_root=inputs, device='cpu'), result)
            fit_hook.assert_called_once()
            self.assertEqual(load.call_count, 1)
            held = folder / 'private_DO_NOT_UPLOAD' / 'test_decisions.npz'
            with held.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed artifacts'):
                temporal.run_temporal_dual(output, data_root=inputs, device='cpu')
            plan = result['artifacts']['plan.json']
            audit = result['artifacts']['data_audit.json']
            with self.assertRaisesRegex(ValueError, 'case artifact changed'):
                temporal._load_case(folder, 42, plan, audit)

    def test_interrupted_seed_refits_in_a_fresh_attempt_and_publishes_once(self):
        with TemporaryDirectory() as raw, ExitStack() as stack:
            folder = Path(raw) / 'seed_42'
            plan, audit = '1' * 64, '2' * 64
            staged_paths = []

            def fit(staged, data, cli, seed, plan_sha256, audit_sha256):
                self.assertFalse(folder.exists())
                self.assertFalse(staged.exists())
                staged.mkdir()
                staged_paths.append(staged)
                lock = {'partition_sha256': '3' * 64, 'plan_sha256': plan_sha256,
                        'data_audit_sha256': audit_sha256, 'seed': seed, 'state': len(staged_paths)}
                temporal._write(staged / 'temporal_lock.json', lock)
                if len(staged_paths) == 1:
                    raise KeyboardInterrupt
                temporal._write(staged / 'temporal_result.json', {
                    'dataset': temporal.DATASET, 'protocol': temporal.PROTOCOL, 'seed': seed,
                    'partition_sha256': lock['partition_sha256'],
                    'temporal_lock_sha256': temporal._hash(staged / 'temporal_lock.json'),
                })
                (staged / 'private_DO_NOT_UPLOAD').mkdir()
                for name in ('val', 'test'):
                    np.savez(staged / 'private_DO_NOT_UPLOAD' / f'{name}_decisions.npz', fixture=np.array([1]))
                temporal._write(staged / 'case.complete.json', {
                    'status': 'completed', 'dataset': temporal.DATASET, 'seed': seed,
                    'plan_sha256': plan_sha256, 'data_audit_sha256': audit_sha256,
                    'artifacts': temporal._bindings(staged, temporal.CASE_FILES),
                })

            stack.enter_context(patch.object(temporal, 'verify_reference_roster'))
            fitter = stack.enter_context(patch.object(temporal, '_case', side_effect=fit))
            with self.assertRaises(KeyboardInterrupt):
                temporal._verified_seed(folder, None, None, 42, plan, audit)
            self.assertFalse(folder.exists())
            # A process killed by the OS may also leave an attempt directory behind.
            orphan = folder.parent / '.seed_42_attempt_abandoned' / folder.name
            orphan.mkdir(parents=True)
            temporal._write(orphan / 'temporal_lock.json', {'state': 'previous incomplete fit'})
            result = temporal._verified_seed(folder, None, None, 42, plan, audit)
            self.assertNotEqual(staged_paths[0], staged_paths[1])
            self.assertEqual(temporal._read(folder / 'temporal_lock.json')['state'], 2)
            self.assertEqual(temporal._verified_seed(folder, None, None, 42, plan, audit), result)
            with (folder / 'temporal_result.json').open('ab') as stream:
                stream.write(b' ')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                temporal._verified_seed(folder, None, None, 42, plan, audit)
            self.assertEqual(fitter.call_count, 2)

    def test_failed_val_replay_withholds_test_and_completion(self):
        fitted = {
            'dataset': temporal.DATASET, 'protocol': temporal.PROTOCOL, 'seed': 42,
            'settings': {'test_evaluated': False, 'train_sampling': 'all_rows', 'portable_detector': 'binary_swa',
                         'cal_split_protocol': 'exact_feature_group'},
            'calibration': [{'mode': reserved.MODES[0], 'client': i, 'threshold': .7} for i in range(3)],
        }
        with TemporaryDirectory() as raw, ExitStack() as stack:
            folder = Path(raw)
            stack.enter_context(patch.object(temporal, '_run_case', return_value=fitted))
            verify = stack.enter_context(patch.object(temporal._Replay, 'verify_frozen_rules',
                                                     side_effect=ValueError('VAL decisions differ')))
            score = stack.enter_context(patch.object(temporal, '_test_rows'))
            with self.assertRaisesRegex(ValueError, 'VAL decisions differ'):
                temporal._case(folder, synthetic_dataset(), synthetic_cli(folder), 42, '1' * 64, '2' * 64)
            verify.assert_called_once_with([.7, .7, .7])
            score.assert_not_called()
            self.assertFalse((folder / 'temporal_lock.json').exists())
            self.assertFalse((folder / 'case.complete.json').exists())

    def test_failed_development_fit_stops_before_test(self):
        with TemporaryDirectory() as raw, ExitStack() as stack:
            folder = Path(raw)
            stack.enter_context(patch.object(temporal, '_run_case', side_effect=ValueError('fit failed')))
            score = stack.enter_context(patch.object(temporal, '_test_rows'))
            with self.assertRaisesRegex(ValueError, 'fit failed'):
                temporal._case(folder, synthetic_dataset(), synthetic_cli(folder), 42, '1' * 64, '2' * 64)
            score.assert_not_called()
            self.assertFalse((folder / 'case.complete.json').exists())

    def test_output_under_data_directory_is_rejected_before_loading(self):
        with TemporaryDirectory() as raw:
            data_root = Path(raw) / 'dataset'
            data_root.mkdir()
            with patch.object(temporal, 'load_temporal_data') as load, self.assertRaises(ValueError):
                temporal.run_temporal_dual(data_root / 'results', data_root=data_root, device='cpu')
            load.assert_not_called()
