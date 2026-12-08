"""Verify the archived NB15 baseline, matched populations and paired percentages."""

import copy
import unittest

from src import revision_temporal_reference as ref
from src.revision_run import SEEDS
from src.revision_v12 import _read


class TemporalReferenceTests(unittest.TestCase):
    def setUp(self):
        self.original = _read(ref.REFERENCE)

    def _example_cases(self):
        result = []
        for seed in SEEDS:
            archived = self.original['cases'][str(seed)]
            evaluations = [
                {'role': role, 'mode': new, 'metrics': archived['metrics'][role][old].copy(),
                 'per_class': [{'class': k, 'support': v} for k, v in self.original['support'][role].items()]}
                for role in ref.ROLES for new, old in ref.MODE_PAIRS.items()
            ]
            result.append({'dataset': ref.DATASET, 'seed': seed, 'partition_sha256': archived['partition_sha256'],
                           'evaluations': evaluations})
        return result

    def test_packaged_reference_reproduces_published_later_day_population_and_scores(self):
        self.assertEqual(sum(self.original['support']['test'].values()), 953932)
        self.assertEqual(sum(self.original['support']['test_unique_unseen'].values()), 940430)
        full = [self.original['cases'][str(seed)]['metrics']['test_unique_unseen']['full'] for seed in SEEDS]
        for metric, expected in [('macro_f1', 32.72), ('fnr', 42.78)]:
            self.assertAlmostEqual(100 * sum(r[metric] for r in full) / len(full), expected, places=2)

    def test_combines_paired_seeds_and_uses_points_for_the_interval(self):
        cases = self._example_cases()
        for case in cases:
            for e in case['evaluations']:
                if e['mode'] == 'fixed_base_full' and e['role'] == 'test_unique_unseen':
                    e['metrics']['macro_f1'] += .02
        contrasts = ref.compare_reference(cases)
        rows = ref.reference_summary(contrasts)
        self.assertEqual(len(contrasts), 150)
        self.assertEqual(len(rows), 30)
        changed = [r for r in rows if abs(r['mean_pp']) > 1e-10]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0]['paired_seeds'], 5)
        for field in ('mean_pp', 'ci95_low_pp', 'ci95_high_pp'):
            self.assertAlmostEqual(changed[0][field], 2.0)

    def test_rejects_different_clients_populations_or_duplicate_seeds(self):
        cases = self._example_cases()
        with self.assertRaisesRegex(ValueError, 'five temporal seeds'):
            ref.compare_reference([cases[0], *cases[:-1]])
        changed = copy.deepcopy(cases)
        changed[0]['partition_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Client allocation'):
            ref.compare_reference(changed)
        cases[0]['evaluations'][0]['per_class'][0]['support'] += 1
        with self.assertRaisesRegex(ValueError, 'class support'):
            ref.compare_reference(cases)

    def test_rejects_different_source_audit(self):
        with self.assertRaisesRegex(ValueError, 'time splits'):
            ref.verify_reference_audit({'split_protocol': 'grouped'})
