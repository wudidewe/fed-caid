"""Exercise the reviewer exporter using saved decisions without fitting a model."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import revision_review_evidence as evidence
from src import revision_temporal_dual as temporal
from src.revision_reserved_test import MODES, ROLES, _measure
from src.revision_v12 import _bindings, _hash, _write


def _rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class ReviewEvidenceExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'run'
        self.output = self.root / 'evidence'
        self.dataset = 'CIC-IoV-2024'
        self.folder = self.source / self.dataset / 'seed_42'
        private = self.folder / evidence.PRIVATE
        private.mkdir(parents=True)
        self.plan = {
            'schema': 1,
            'datasets': [self.dataset],
            'seeds': [42, 43],
            'report_roles': list(ROLES),
            'test_selection_for_training_or_thresholds': False,
            'reference_origin': 'synthetic development replay',
            'scope': 'synthetic smoke',
            'smoke': True,
        }
        _write(self.source / 'plan.json', self.plan)
        _write(self.folder.parent / 'data_audit.json', {'synthetic_only': True})
        _write(self.folder / 'val_replay.json', {'status': 'matched'})
        actual = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        p = np.array([0.8, 0.1, 0.9, 0.9, 0.9, 0.9])
        base = np.array([3, 0, 1, 2, 1, 1])
        local = np.array([3, 0, 2, 1, 3, 2])
        arrays = {
            'actual': actual,
            'alarm_probability': p,
            'client': np.arange(6) % 3,
            MODES[0]: base,
            MODES[1]: local,
            MODES[2]: base,
        }
        selection = np.array([False, True, False, False, False, False])
        for role in ('val', 'test'):
            extra = {'unique_unseen': selection} if role == 'test' else {}
            np.savez_compressed(private / (role + '_decisions.npz'), **arrays, **extra)
        evaluations, changes = [], []
        for role in ROLES:
            view = selection if role == 'test_unique_unseen' else slice(None)
            measured, delta = _measure(role, arrays, view, ['BENIGN', 'one', 'two', 'unsupported'])
            evaluations.extend(measured)
            changes.extend(delta)
        case = {
            'dataset': self.dataset,
            'seed': 42,
            'evaluations': evaluations,
            'paired_decision_changes': changes,
            'artifacts': _bindings(self.folder, evidence.CASE_ARTIFACTS),
        }
        _write(self.folder / 'reserved_result.json', case)

    def test_partial_reports_changes_in_both_directions_and_unsupported_false_alarms(self):
        summary = evidence.run_review_evidence(self.source, self.output)
        self.assertEqual(
            (summary['status'], summary['verified_cases'], summary['planned_cases']), ('partial', 1, 2)
        )
        self.assertFalse((self.source / 'complete.json').exists())
        self.assertFalse((self.output / 'complete.json').exists())
        rows = _rows(self.output / 'case_progress.csv')
        self.assertEqual([r['case_status'] for r in rows], ['verified', 'not_started'])
        before, after = MODES[:2]
        transitions = [
            r
            for r in _rows(self.output / 'decision_transitions.csv')
            if r['from_mode'] == before and r['to_mode'] == after
        ]
        full, _, unique = transitions
        self.assertEqual(
            [
                int(full[k])
                for k in (
                    'rows',
                    'alarms',
                    'wrong_to_correct',
                    'correct_to_wrong',
                    'wrong_to_other_wrong',
                    'subtype_changes',
                )
            ],
            [6, 5, 2, 1, 1, 4],
        )
        self.assertEqual(unique['fraction_of_alarms_changed'], 'NA')
        dest = [
            r
            for r in _rows(self.output / 'false_alarm_destinations.csv')
            if r['mode'] == before and r['class'] == 'unsupported'
        ]
        self.assertEqual(dest[0]['false_alarms_to_unsupported'], '1')
        self.assertEqual(dest[0]['unsupported_share_of_all_false_alarms'], '1.0')
        self.assertEqual(dest[2]['share_of_all_false_alarms'], 'NA')

    def test_does_not_write_into_source_or_overwrite_an_existing_folder(self):
        self.output.mkdir()
        for output in (self.source, self.root, self.source / 'exports', self.output):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'new output'):
                evidence.run_review_evidence(self.source, output)
            self.assertFalse((output / 'evidence_status.json').exists())

    def test_tiers_keep_absent_recall_undefined_and_exclude_benign(self):
        labels = ['BENIGN', 'absent', 'a', 'b', 'c', 'd', 'e']
        counts = [100, 0, 1, 29, 30, 999, 1000]
        tp = [100, 0, 1, 0, 15, 0, 250]
        classes = [
            {'class': name, 'support': n, 'recall': t / n if n else None}
            for name, n, t in zip(labels, counts, tp, strict=True)
        ]
        tiers = list(evidence._support_tier_rows({}, MODES[0], classes, np.diag(tp).tolist()))
        self.assertEqual(sum(r['class_count'] for r in tiers), 6)
        self.assertEqual(tiers[0]['supported_zero_recall_classes'], 'NA')
        self.assertEqual(tiers[0]['class_mean_recall'], 'NA')
        self.assertEqual(tiers[0]['row_weighted_recall'], 'NA')
        self.assertEqual(tiers[1]['class_mean_recall'], .5)
        self.assertEqual(tiers[1]['row_weighted_recall'], 1 / 30)
        self.assertEqual(tiers[1]['supported_zero_recall_classes'], 1)
        self.assertEqual([r['classes'] for r in tiers], ['absent', 'a | b', 'c', 'd', 'e'])

    def test_all_three_effects_are_paired_by_seed_and_incomplete_intervals_are_suppressed(self):
        evidence.run_review_evidence(self.source, self.output)
        read = _rows(self.output / 'paired_intervals.csv')
        val = [r for r in read if r['role'] == 'val' and r['metric'] == 'accuracy']
        self.assertEqual({r['contrast'] for r in val}, set(evidence.CONTRAST_NAMES))
        self.assertTrue(all(r['ci95_low_pp'] == 'NA' and r['interval_status'] == 'incomplete_seed_set' for r in val))
        tables = {name: [] for name in evidence.FIELDS}
        for seed, values in [(42, (.3, .5, .4)), (43, (.2, .4, .3))]:
            for mode, value in zip(MODES, values, strict=True):
                tables['metrics_by_seed'].append({
                    'seed': seed, 'mode': mode, 'role': 'test', 'dataset': 'NB15', 'protocol': 'grouped',
                    'run_status': 'complete', **dict.fromkeys(evidence.METRICS, value),
                    'fnr': 'NA' if seed == 43 else value,
                })
        evidence._paired_tables(tables, [43, 42])
        per_pair = {r['contrast']: r for r in tables['paired_intervals'] if r['metric'] == 'accuracy'}
        for contrast, expected in zip(evidence.CONTRAST_NAMES, (20, -10, 10), strict=True):
            r = per_pair[contrast]
            self.assertEqual(r['seeds_with_metric'], 2)
            self.assertEqual(r['interval_status'], 'complete')
            for key in ('mean_delta_pp', 'ci95_low_pp', 'ci95_high_pp'):
                self.assertAlmostEqual(r[key], expected)
        self.assertTrue(all(r['ci95_high_pp'] == 'NA' and r['interval_status'] == 'undefined_metric'
                            for r in tables['paired_intervals'] if r['metric'] == 'fnr'))

    def test_temporal_export_uses_locked_source_and_the_same_three_within_model_contrasts(self):
        from shutil import copy2
        from src.revision_temporal_reference import REFERENCE as temporal_reference

        source = self.root / 'later'
        folder = source / 'seed_42'
        (folder / evidence.PRIVATE).mkdir(parents=True)
        dataset = temporal.DATASET
        scope = 'later day within one capture'
        _write(source / 'plan.json', {
            'schema': 1, 'dataset': dataset, 'protocol': temporal.PROTOCOL, 'seeds': [42],
            'roles': list(ROLES), 'modes': list(MODES), 'scope': scope,
            'test_used_for_selection': False, 'external_capture': False, 'earlier_role_exact_input_purge': True,
            'detector': 'binary_swa', 'alarm_rule': 'local_scalar_cal',
            'historical_single_output_reference_sha256': _hash(temporal_reference),
        })
        _write(source / 'data_audit.json', {'synthetic_only': True})
        identity = {
            'dataset': dataset, 'seed': 42, 'plan_sha256': _hash(source / 'plan.json'),
            'data_audit_sha256': _hash(source / 'data_audit.json'),
        }
        _write(folder / 'temporal_lock.json', {**identity, 'partition_sha256': 'same roster'})
        case = json.loads((self.folder / 'reserved_result.json').read_text())
        _write(folder / 'temporal_result.json', {
            **case, 'dataset': dataset, 'protocol': temporal.PROTOCOL, 'partition_sha256': 'same roster',
            'temporal_lock_sha256': _hash(folder / 'temporal_lock.json'),
        })
        for role in ('val', 'test'):
            name = evidence.PRIVATE + '/' + role + '_decisions.npz'
            copy2(self.folder / name, folder / name)
        _write(folder / 'case.complete.json', {
            **identity, 'status': 'completed', 'artifacts': _bindings(folder, temporal.CASE_FILES),
        })
        for name in temporal.TABLES:
            (source / name).write_text('fixture\n')
        inventory = [p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()]
        _write(source / 'complete.json', {'status': 'completed', 'scope': scope, 'cases': 1,
                                         'artifacts': _bindings(source, inventory)})
        with (patch.object(temporal, 'SEEDS', (42,)), patch.object(temporal, 'verify_reference_roster'),
              patch('src.revision_temporal_reference.verify_reference_audit')):
            result = evidence.run_review_evidence(source, self.output)
            self.assertTrue(result['final_run_receipt_verified'])
            self.assertFalse(result['published_val_reference_checked'])
            pairs = _rows(self.output / 'paired_intervals.csv')
            self.assertEqual({r['protocol'] for r in pairs}, {temporal.PROTOCOL})
            self.assertEqual(len(pairs), 3 * len(ROLES) * len(evidence.METRICS))
            with (source / 'per_class.csv').open('a') as stream:
                stream.write('changed')
            with self.assertRaisesRegex(ValueError, 'Final temporal receipt'):
                evidence.run_review_evidence(source, self.root / 'invalid')

    def test_alternative_reference_is_not_reported_as_verified_against_the_paper(self):
        _write(self.source / 'plan.json', {**self.plan, 'reference_origin': 'selected full run'})
        result = evidence.run_review_evidence(self.source, self.output)
        self.assertFalse(result['published_val_reference_checked'])
        self.assertEqual(
            result['exporter_source_sha256']['revision_review_evidence.py'], _hash(Path(evidence.__file__))
        )

    def test_write_failure_leaves_no_partial_output(self):
        with patch.object(evidence, 'write_csv', side_effect=OSError('disk full')), self.assertRaises(OSError):
            evidence.run_review_evidence(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(any(self.root.glob('.review_export_*')))

    def test_invalid_case_hash_aborts_before_writing_output(self):
        path = self.folder / 'private_DO_NOT_UPLOAD' / 'val_decisions.npz'
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            evidence.run_review_evidence(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_forged_change_count_rejected_against_predictions(self):
        path = self.folder / 'reserved_result.json'
        c = json.loads(path.read_text())
        c['paired_decision_changes'][0]['subtype_changes'] = 0
        _write(path, c)
        with self.assertRaisesRegex(ValueError, 'Paired decisions'):
            evidence.run_review_evidence(self.source, self.output)

    def test_completed_run_verifies_final_tables_and_their_hashes(self):
        _write(self.source / 'plan.json', {**self.plan, 'seeds': [42]})
        for name in evidence.FINAL_TABLES:
            (self.source / name).write_text('fixture\n')
        files = [p.relative_to(self.source).as_posix() for p in self.source.rglob('*') if p.is_file()]
        receipt = {
            'status': 'completed',
            'scope': self.plan['scope'],
            'cases': 1,
            'artifacts': _bindings(self.source, files),
        }
        _write(self.source / 'complete.json', receipt)
        s = evidence.run_review_evidence(self.source, self.output)
        self.assertEqual(s['status'], 'complete')
        self.assertTrue(s['final_run_receipt_verified'])
        self.assertEqual(s['source_sha256']['complete.json'], _hash(self.source / 'complete.json'))
        (self.source / evidence.FINAL_TABLES[0]).write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Final complete'):
            evidence.run_review_evidence(self.source, self.root / 'invalid')


if __name__ == '__main__':
    unittest.main()
