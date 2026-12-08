"""Export the original single-output TabM controls and paired effects for Table B4."""

import argparse
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from .experiment_config import DATASETS
from .revision_benchmark_matrix import _rows, _validate_plan
from .revision_report import summarize, write_csv
from .revision_run import SEEDS
from .revision_v12 import _bindings, _hash, _read, _write

BRANCHES = {
    'base_threshold': 'Local detector with scalar CAL',
    'local_only': 'Local detector with local adapter',
    'full': 'Local detector with federated adapter',
    'fedavg_threshold': 'Full weight FedAvg with scalar CAL',
}
CONTRASTS = (
    ('local_only', 'base_threshold'), ('full', 'local_only'), ('full', 'base_threshold'),
    ('base_threshold', 'fedavg_threshold'), ('full', 'fedavg_threshold'),
)
METRICS = ('accuracy', 'macro_f1', 'weighted_f1', 'far', 'fnr')
SOURCES = ('run.json', 'complete.json', 'paper_baseline.csv', 'metrics_by_seed.csv', 'communication.csv')


def _verified_sources(run):
    """Confirm each input against the completed benchmark stage in this run."""
    receipt = _read(run / 'final_complete.json')
    state_path = run / 'final_state.json'
    if receipt['state_sha256'] != _hash(state_path):
        raise ValueError('The run state does not match its completion receipt')
    stage = _read(state_path)['benchmark_matrix']
    if (stage['status'] != 'completed' or stage['scientific_status'] != 'grouped_development_original_adapter'
            or stage['test_evaluated'] is not False):
        raise ValueError('Table B4 requires the completed original TabM grouped VAL stage')
    root = run / 'benchmark_matrix'
    hashes = _bindings(root, SOURCES)
    if any(stage['artifacts'].get(name) != digest for name, digest in hashes.items()):
        raise ValueError('A benchmark input differs from the recorded stage artifact')
    _validate_plan(root, SEEDS, smoke=False)
    if _read(root / 'complete.json') != {'replicates': len(DATASETS) * len(SEEDS), 'data_audits': len(DATASETS)}:
        raise ValueError('The benchmark matrix is incomplete')
    return hashes


def _index(rows, modes, *, by_seed=False):
    """Require distinct complete branch observations from the registered scenario."""
    records = {}
    for row in rows:
        if row['mode'] not in modes:
            continue
        if (row['protocol'], row['scenario'], int(row['clients']), float(row['alpha'])) != ('grouped', 'main', 3, 0.8):
            raise ValueError('Mismatched grouped benchmark settings')
        if 'role' in row and row['role'] != 'val':
            raise ValueError('Table B4 requires grouped VAL observations')
        key = (row['dataset'], row['mode'])
        if by_seed:
            key += (int(row['seed']),)
        if key in records:
            raise ValueError(f'Duplicate benchmark observation: {key}')
        records[key] = row
    expected = {(d, m) for d in DATASETS for m in modes}
    if by_seed:
        expected = {(*key, seed) for key in expected for seed in SEEDS}
    if records.keys() != expected:
        raise ValueError('Incomplete or unexpected benchmark observation')
    return records


def _tables(root):
    baseline = _index(_rows(root, 'paper_baseline.csv'), BRANCHES)
    observations = _index(_rows(root, 'metrics_by_seed.csv'), BRANCHES, by_seed=True)
    payload = _index(_rows(root, 'communication.csv'), ('full', 'fedavg'), by_seed=True)
    absolute, paired = [], []
    for dataset in DATASETS:
        for seed in SEEDS:
            counts = {tuple(observations[dataset, mode, seed][k] for k in ('rows', 'observed_classes', 'defined_classes'))
                      for mode in BRANCHES}
            if len(counts) != 1:
                raise ValueError(f'Benchmark populations differ for {dataset}, seed {seed}')
        for mode, label in BRANCHES.items():
            entry = baseline[dataset, mode]
            comm_mode = {'full': 'full', 'fedavg_threshold': 'fedavg'}.get(mode)
            bytes_per_round = int(float(entry['round_payload_bytes_mean']))
            if comm_mode:
                native = {int(payload[dataset, comm_mode, seed]['round_payload_bytes']) for seed in SEEDS}
                if native != {bytes_per_round} or bytes_per_round <= 0:
                    raise ValueError(f'Inconsistent round payload for {dataset}, {mode}')
            elif bytes_per_round != 0:
                raise ValueError(f'Unexpected local communication for {dataset}, {mode}')
            row = {'dataset': dataset, 'architecture': 'single_output_tabm', 'role': 'grouped VAL',
                   'mode': mode, 'method': label, 'seeds': len(SEEDS),
                   'observed_classes': entry['observed_classes'], 'defined_classes': entry['defined_classes'],
                   'logical_bytes_per_round': bytes_per_round,
                   'logical_training_bytes': int(float(entry['training_payload_bytes_mean'])),
                   'shared_preprocessing_setup_bytes': entry['shared_preprocessing_setup_payload_bytes_mean']}
            for metric in METRICS:
                stats = summarize([float(observations[dataset, mode, seed][metric]) for seed in SEEDS])
                for field, stat, suffix in (('mean', 'mean', 'mean_pct'), ('sd', 'seed_sd', 'sd_pp')):
                    if not isclose(stats[stat], float(entry[f'{metric}_{field}']), abs_tol=1e-12):
                        raise ValueError(f'Summary differs from seed values for {dataset}, {mode}, {metric}')
                    row[f'{metric}_{suffix}'] = 100 * stats[stat]
            absolute.append(row)
        for candidate, reference in CONTRASTS:
            for metric in METRICS:
                delta = [float(observations[dataset, candidate, seed][metric])
                         - float(observations[dataset, reference, seed][metric]) for seed in SEEDS]
                stats = summarize(delta, bounds=(-1, 1))
                paired.append({'dataset': dataset, 'architecture': 'single_output_tabm', 'role': 'grouped VAL',
                               'candidate': candidate, 'reference': reference, 'metric': metric, 'seeds': len(SEEDS),
                               **{f'{k}_pp': 100 * stats[k] for k in ('mean', 'seed_sd', 'ci95_low', 'ci95_high')}})
    return absolute, paired


def export_table_b4(source, output):
    """Publish the verified comparison in a fresh folder without retraining."""
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Use a new output folder outside the recorded source run')
    inputs = _verified_sources(source)
    absolute, paired = _tables(source / 'benchmark_matrix')
    if _verified_sources(source) != inputs:
        raise ValueError('Benchmark sources changed during export')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / 'result'
        pending.mkdir()
        names = ('table_b4_fedavg_isolation.csv', 'table_b4_paired_contrasts.csv')
        for name, rows in zip(names, (absolute, paired), strict=True):
            write_csv(pending / name, rows)
        _write(pending / 'complete.json', {
            'stage': 'benchmark_matrix', 'source_run': str(source), 'input_sha256': inputs,
            'source_state_sha256': _hash(source / 'final_state.json'),
            'metric_scope': 'Single-output TabM; grouped VAL; five paired seeds on the same partition.',
            'cost_scope': 'Logical model payload across all three clients per round. Setup reported separately.',
            'interpretation': 'FedAvg compares complete systems with different preprocessing and client weighting. '
                              'The full versus local adapter comparison evaluates the added exchange step.',
            'confidence_interval': 'Paired Student t interval across seeds on a fixed population.',
            'rows': len(absolute), 'contrasts_by_metric': len(paired), 'artifacts': _bindings(pending, names),
        })
        pending.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Completed main experiment run directory')
    parser.add_argument('--out', type=Path, required=True, help='New directory for the verified tables')
    args = parser.parse_args(argv)
    print(f'FedCAID | Table B4 | {export_table_b4(args.source, args.out)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
