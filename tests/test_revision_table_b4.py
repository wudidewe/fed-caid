"""Check the matched single-output controls and their source bindings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src import revision_table_b4 as b4
from src.revision_fresh_report import _matrix_lines
from src.revision_v12 import _bindings, _hash, _read, _write


class TableB4Test(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / 'run'
        self.stage = self.source / 'benchmark_matrix'
        self.stage.mkdir(parents=True)
        matrix = [{'dataset': d, 'protocol': 'grouped', 'scenarios': [['main', 3, 0.8]]} for d in b4.DATASETS]
        _write(self.stage / 'run.json', {
            'matrix': matrix, 'seeds': list(b4.SEEDS), 'synthetic_only': False, 'no_tcp': True,
            'revision_v6': {'evaluation_stage': 'development_only', 'cal_split_protocol': 'exact_feature_group',
                            'threshold_insufficient_policy': 'disable'},
        })
        _write(self.stage / 'complete.json', {'replicates': 20, 'data_audits': 4})
        absolute, seeds, payload = [], [], []
        for dataset in b4.DATASETS:
            for i, mode in enumerate(b4.BRANCHES):
                prefix = {'dataset': dataset, 'protocol': 'grouped', 'scenario': 'main', 'clients': 3, 'alpha': 0.8}
                base = dict(prefix, role='val', mode=mode, observed_classes=4, defined_classes=6)
                score = (50 - i) / 100
                logical_bytes = {'full': 440, 'fedavg_threshold': 1000}.get(mode, 0)
                absolute.append({**base, **{f'{m}_mean': score for m in b4.METRICS},
                                 **{f'{m}_sd': 0 for m in b4.METRICS}, 'round_payload_bytes_mean': logical_bytes,
                                 'training_payload_bytes_mean': 3 * logical_bytes,
                                 'shared_preprocessing_setup_payload_bytes_mean': 0})
                for seed in b4.SEEDS:
                    seeds.append({**base, 'seed': seed, 'rows': 40, **dict.fromkeys(b4.METRICS, score)})
                    if logical_bytes:
                        payload.append(dict(prefix, seed=seed, mode='full' if mode == 'full' else 'fedavg',
                                            round_payload_bytes=logical_bytes))
        for name, rows in zip(('paper_baseline.csv', 'metrics_by_seed.csv', 'communication.csv'),
                              (absolute, seeds, payload), strict=True):
            b4.write_csv(self.stage / name, rows)
        stage = {'status': 'completed', 'scientific_status': 'grouped_development_original_adapter',
                 'test_evaluated': False, 'artifacts': _bindings(self.stage, b4.SOURCES)}
        _write(self.source / 'final_state.json', {'benchmark_matrix': stage})
        _write(self.source / 'final_complete.json', {'state_sha256': _hash(self.source / 'final_state.json')})

    def test_export_pairs_within_original_architecture_and_checks_cost_scope(self):
        out = b4.export_table_b4(self.source, Path(self.temp.name) / 'export')
        absolute = list(b4._rows(out, 'table_b4_fedavg_isolation.csv'))
        self.assertEqual(len(absolute), len(b4.DATASETS) * len(b4.BRANCHES))
        self.assertEqual({r['architecture'] for r in absolute}, {'single_output_tabm'})
        self.assertEqual({r['logical_bytes_per_round'] for r in absolute if r['mode'] in ('base_threshold', 'local_only')}, {'0'})
        paired = list(b4._rows(out, 'table_b4_paired_contrasts.csv'))
        row = next(r for r in paired if r['candidate'] == 'full' and r['reference'] == 'local_only')
        self.assertAlmostEqual(float(row['mean_pp']), -1)
        self.assertEqual(row['ci95_low_pp'], row['ci95_high_pp'])
        self.assertEqual(_read(out / 'complete.json')['artifacts']['table_b4_paired_contrasts.csv'],
                         _hash(out / 'table_b4_paired_contrasts.csv'))

    def test_rejects_modified_native_input_before_publishing(self):
        with (self.stage / 'communication.csv').open('a', encoding='utf-8') as stream:
            stream.write('\n')
        out = Path(self.temp.name) / 'export'
        with self.assertRaisesRegex(ValueError, 'artifact'):
            b4.export_table_b4(self.source, out)
        self.assertFalse(out.exists())

    def test_markdown_lists_both_zero_exchange_branches(self):
        rows = [{'dataset': 'test', 'mode': mode, 'observed_classes': 2, 'defined_classes': 3,
                 'zero_support_classes': 'absent', 'zero_recall_classes_any_seed': '',
                 'macro_f1_mean': 0.5, 'far_max': 0.01, 'far_seeds_over_cap': 0, 'far_observed_seeds': 5,
                 'round_payload_bytes_mean': n} for mode, n in zip(b4.BRANCHES, (0, 0, 440, 1000), strict=True)]
        lines = [line for line in _matrix_lines(rows, original=True) if line.startswith('| test |')]
        self.assertEqual(len(lines), 4)
        self.assertEqual(sum(line.endswith('| 0 |') for line in lines), 2)


if __name__ == '__main__':
    unittest.main()
