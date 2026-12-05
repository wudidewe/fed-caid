"""Evaluate the registered dual head model on grouped TEST after reproducing its VAL result."""

import argparse
import json
import platform
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from . import utils as core
from .experiment_config import DATASETS, ROOT
from .privacy_core import ClassScoreAdapter
from .revision_adaptation import _fixed_alarm_labels
from .revision_data import load_revision_data
from .revision_report import score, summarize, write_csv
from .revision_run import SEEDS, _parser, _roster_hash, _run_case, _source_hashes, _synthetic, allocate_clients, grouped_validation_arguments
from .revision_v12 import _bindings, _hash, _output_lock, _read, _write

MODES = ('base_threshold', 'fixed_base_local', 'fixed_base_full')
METRICS = ('accuracy', 'macro_f1', 'weighted_f1', 'far', 'fnr')
REFERENCE = Path(__file__).parent / 'fedcaid_resources' / 'reserved_val_reference.json'
TOLERANCE = 1e-7
ROLES = ('val', 'test', 'test_unique_unseen')


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _reference_case(case):
    """Reduce an archived development case to replay checks without exposing row records."""
    settings = case['settings']
    if (case['protocol'] != 'grouped' or case['scenario'] != 'main' or settings.get('test_evaluated') is not False
            or settings.get('portable_detector') != 'binary_swa' or settings['train_sampling'] != 'all_rows'):
        raise ValueError('Expected the grouped, development-only dual head primary model')
    rows = {row['mode']: row for row in case['evaluations'] if row['role'] == 'val'}
    calibration = sorted((r for r in case['calibration'] if r['mode'] == 'base_threshold'), key=lambda r: r['client'])
    if [r['client'] for r in calibration] != list(range(case['clients'])):
        raise ValueError('Missing or duplicated local CAL thresholds')
    return {
        'settings_sha256': _digest({k: v for k, v in settings.items() if k != 'device'}),
        'partition_sha256': case['partition_sha256'],
        'cal_split_sha256': settings['cal_split_audit']['assignment_sha256'],
        'thresholds': [r['threshold'] for r in calibration],
        'val_confusion_sha256': {mode: _digest(rows[mode]['matrix']) for mode in MODES},
        'val_metrics': {mode: rows[mode]['metrics'] for mode in MODES},
    }


def build_reference(archive, datasets=DATASETS, seeds=SEEDS):
    """Extract public replay targets from a completed dual head grouped VAL stage."""
    stage = Path(archive).resolve()
    if (stage / 'alarm_comparison').is_dir():
        stage = stage / 'alarm_comparison'
    receipt = _read(stage / 'complete.json')
    if (receipt.get('status') != 'completed' or receipt.get('primary_detector') != 'binary_swa'
            or receipt.get('primary_alarm_policy') != 'local_scalar_cal' or receipt.get('test_evaluated') is not False
            or receipt.get('smoke') is not False or receipt.get('reference_paired') is not True):
        raise ValueError('Use a completed primary alarm_comparison archive')
    result = {'schema': 1, 'archive_receipt_sha256': _hash(stage / 'complete.json'), 'datasets': {}}
    for dataset in datasets:
        prefix = f'experiment/{dataset}/grouped/'
        names = [prefix + 'data_audit.json', *(prefix + f'main/seed_{s}/result.json' for s in seeds)]
        if _bindings(stage, names) != {name: receipt['artifacts'][name] for name in names}:
            raise ValueError(f'Changed primary run artifacts for {dataset}')
        cases = {}
        for seed, path in zip(seeds, names[1:], strict=True):
            case = _read(stage / path)
            if case['dataset'] != dataset or case['seed'] != seed:
                raise ValueError(f'Wrong reference identity in {path}')
            cases[str(seed)] = _reference_case(case)
        result['datasets'][dataset] = {'audit_sha256': _digest(_read(stage / names[0])), 'cases': cases}
    return result


def _verify_replay(expected, actual):
    for key in ('settings_sha256', 'partition_sha256', 'cal_split_sha256', 'val_confusion_sha256'):
        if expected[key] != actual[key]:
            raise ValueError(f'VAL replay failed at {key}. TEST inference was not started for this case.')
    if not np.allclose(expected['thresholds'], actual['thresholds'], atol=TOLERANCE, rtol=0):
        raise ValueError('Local CAL thresholds failed replay; TEST inference was withheld')
    for mode in MODES:
        for metric, reference in expected['val_metrics'][mode].items():
            value = actual['val_metrics'][mode][metric]
            if reference is None or value is None:
                matched = reference is value
            else:
                matched = abs(value - reference) <= TOLERANCE
            if not matched:
                raise ValueError(f'{mode}/{metric} failed VAL replay; TEST inference was withheld')


class _Replay:
    """Retain fitted detectors and adapter vectors until the development gate passes."""

    def __init__(self):
        self.vectors = {}

    def capture_vector(self, mode, index, vector):
        if mode in ('local_only', 'full'):
            self.vectors[mode, index] = np.asarray(vector, dtype=float).copy()

    def capture_development(self, roster, clients, predictions, scores):
        self.roster = roster
        self.detectors = [c.measure_inference for c in clients]
        self.val_labels = {m: predictions[m] for m in MODES}
        self.val_scores = scores['base_threshold']
        self.val_probabilities = [c.eval_probabilities for c in clients]

    def decisions(self, p, client, cutoff):
        branch = core.hierarchical_decisions(p, cutoff)
        base = branch['predicted']
        result = {MODES[0]: base}
        adapter = ClassScoreAdapter(p.shape[1])
        for mode, source in zip(MODES[1:], ('local_only', 'full'), strict=True):
            adapter.set_vector(self.vectors[source, client])
            result[mode] = _fixed_alarm_labels(base, adapter.transform(p))
        return result, branch['attack_score']

    def verify_frozen_rules(self, cutoffs):
        for i, (p, cutoff) in enumerate(zip(self.val_probabilities, cutoffs, strict=True)):
            predicted, scores = self.decisions(p, i, cutoff)
            if (not np.array_equal(scores, self.val_scores[i])
                    or any(not np.array_equal(predicted[m], self.val_labels[m][i]) for m in MODES)):
                raise ValueError('Frozen scoring rules failed to reproduce the per-record VAL decisions')


def _ordered_rows(role, actual, roster):
    """Store arrays indexed by the original row position within the audited role."""
    n = len(actual)
    arrays = {m: np.empty(n, dtype=np.int32) for m in MODES}
    arrays.update(client=np.full(n, -1, dtype=np.int16), alarm_probability=np.empty(n), actual=actual)
    for i, client in enumerate(roster):
        indices = client[role]
        arrays['client'][indices] = i
    if (arrays['client'] < 0).any() or sum(len(c[role]) for c in roster) != n:
        raise ValueError(f'{role} routing must cover every record exactly once')
    return arrays


def _test_rows(data, roster, replay, cutoffs, batch_size):
    features, actual = data.parts['test']
    result = _ordered_rows('test', actual, roster)
    for i, (detector, client, cutoff) in enumerate(zip(replay.detectors, roster, cutoffs, strict=True)):
        model = detector.model.to(detector.device)
        try:
            indices = client['test']
            for start in range(0, len(indices), 32 * batch_size):
                rows = indices[start:start + 32 * batch_size]
                x = detector.transform(features[rows])
                p = core.probabilities(core.log_prediction(model, x, detector.device, batch_size))
                predicted, q = replay.decisions(p, i, cutoff)
                result['alarm_probability'][rows] = q
                for m in MODES:
                    result[m][rows] = predicted[m]
        finally:
            model.cpu()
    return result


def _measure(role, arrays, selection, names):
    actual = arrays['actual'][selection]
    q = arrays['alarm_probability'][selection]
    evaluations, flips = [], []
    for mode in MODES:
        metrics, classes, matrix = score(actual, arrays[mode][selection], q, names)
        evaluations.append({'role': role, 'mode': mode, 'metrics': metrics, 'per_class': classes, 'matrix': matrix})
    for left, right in ((MODES[0], MODES[1]), (MODES[1], MODES[2]), (MODES[0], MODES[2])):
        a, b = arrays[left][selection], arrays[right][selection]
        alarm_flips = int(np.count_nonzero((a > 0) != (b > 0)))
        if alarm_flips:
            raise RuntimeError('A compact adaptation branch changed the fixed binary alarm')
        flips.append({'role': role, 'from_mode': left, 'to_mode': right, 'rows': len(actual),
                      'alarms': int(np.count_nonzero(a)), 'alarm_changes': alarm_flips,
                      'subtype_changes': int(np.count_nonzero(a != b))})
    return evaluations, flips


def _case(data, dataset, seed, args, folder, expected):
    if expected is None:  # Synthetic smoke uses the unmodified development path as an independent reference.
        ref_folder = folder / 'synthetic_reference'
        ref_folder.mkdir(exist_ok=True)
        previous = _run_case(data, dataset, 'grouped', 'main', seed, 3, 0.8, args, ref_folder)
        expected = _reference_case(previous)
    replay = _Replay()
    case = _run_case(data, dataset, 'grouped', 'main', seed, 3, 0.8, args, folder, portable_replay=replay)
    actual = _reference_case(case)
    _verify_replay(expected, actual)
    cutoffs = actual['thresholds']
    replay.verify_frozen_rules(cutoffs)
    roster, _ = allocate_clients(data.parts, len(data.names), 3, 0.8, seed)
    empty_test = np.empty(0, dtype=np.int64)
    if _roster_hash([{**c, 'test': empty_test} for c in roster]) != case['partition_sha256']:
        raise ValueError('Opening TEST changed the original development allocation')
    _write(folder / 'val_replay.json', {'status': 'matched', 'reference_sha256': _digest(expected), **actual})
    val = _ordered_rows('val', data.parts['val'][1], roster)
    for i, client in enumerate(roster):
        val['alarm_probability'][client['val']] = replay.val_scores[i]
        for mode in MODES:
            val[mode][client['val']] = replay.val_labels[mode][i]
    test = _test_rows(data, roster, replay, cutoffs, case['settings']['batch_size'])
    evaluations, changes = [], []
    for role, arrays, view in (('val', val, slice(None)), ('test', test, slice(None)),
                               ('test_unique_unseen', test, data.test_unseen_mask)):
        measured, flipped = _measure(role, arrays, view, data.names)
        evaluations.extend(measured)
        changes.extend(flipped)
    private = folder / 'private_DO_NOT_UPLOAD'
    private.mkdir(exist_ok=True)
    for role, arrays in (('val', val), ('test', test)):
        if role == 'test':
            arrays['unique_unseen'] = data.test_unseen_mask
        np.savez_compressed(private / f'{role}_decisions.npz', **arrays)
    result = {'dataset': dataset, 'seed': seed, 'evaluations': evaluations, 'paired_decision_changes': changes,
              'artifacts': _bindings(folder, ['val_replay.json', 'private_DO_NOT_UPLOAD/val_decisions.npz',
                                              'private_DO_NOT_UPLOAD/test_decisions.npz'])}
    _write(folder / 'reserved_result.json', result)
    return result


def _tables(root, cases):
    by_seed, per_class, switches, summary, paired = [], [], [], [], []
    groups = defaultdict(dict)
    for c in cases:
        keys = {'dataset': c['dataset'], 'seed': c['seed']}
        switches.extend({**keys, **x} for x in c['paired_decision_changes'])
        for row in c['evaluations']:
            prefix = {**keys, 'role': row['role'], 'mode': row['mode']}
            by_seed.append({**prefix, **row['metrics']})
            per_class.extend({**prefix, **x} for x in row['per_class'])
            groups[c['dataset'], row['role'], row['mode']][c['seed']] = row['metrics']
    for (dataset, role, mode), observations in groups.items():
        for metric in METRICS:
            values = [r[metric] for r in observations.values()]
            summary.append({'dataset': dataset, 'role': role, 'mode': mode, 'metric': metric, **summarize(values)})
            if mode == MODES[-1]:
                local = groups[dataset, role, MODES[1]]
                deltas = [r[metric] - local[s][metric] for s, r in observations.items()
                          if r[metric] is not None and local[s][metric] is not None]
                paired.append({'dataset': dataset, 'role': role, 'metric': metric, 'contrast': 'federated_minus_local',
                               **summarize(deltas, bounds=(-1, 1))})
    tables = {'metrics_by_seed.csv': by_seed, 'per_class.csv': per_class, 'decision_changes.csv': switches,
              'metrics_summary.csv': summary, 'paired_intervals.csv': paired}
    for name, rows in tables.items():
        write_csv(root / name, rows)
    return list(tables)


def run_reserved_test(output, project=ROOT, reference=None, *, device='auto', datasets=DATASETS, smoke=False,
                      data_root=None):
    """Replay locked grouped VAL, then score TEST using the same fitted detectors, adapters and thresholds."""
    root = Path(output).resolve()
    sources = Path(data_root).resolve() if data_root else Path(project).resolve() / 'dataset'
    datasets = list(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        raise ValueError('Choose distinct registered datasets')
    if root.is_relative_to(sources) or sources.is_relative_to(root):
        raise ValueError('Output and input data must be separate')
    if device not in ('auto', 'cpu', 'cuda') or (smoke and (device == 'cuda' or reference)):
        raise ValueError('Synthetic smoke uses CPU and a separate synthetic reference')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() and not smoke else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    seeds = [SEEDS[0]] if smoke else list(SEEDS)
    if reference and (root.is_relative_to(Path(reference).resolve()) or Path(reference).resolve().is_relative_to(root)):
        raise ValueError('Reference and study output must be separate')
    baseline = None if smoke else (build_reference(reference, datasets, seeds) if reference else _read(REFERENCE))
    plan = {'schema': 1, 'scope': 'synthetic smoke' if smoke else 'retrospective grouped holdout on the same captures',
            'data_root': str(sources), 'device': device, 'datasets': datasets, 'seeds': seeds,
            'python': platform.python_version(), 'torch': str(torch.__version__), 'smoke': smoke,
            'reference_sha256': _digest(baseline), 'reference_origin': 'synthetic development replay' if smoke else
            ('selected full run' if reference else 'manuscript run_20261122_075325_718eo9nm'),
            'source_sha256': {**_source_hashes(), 'revision_reserved_test.py': _hash(Path(__file__))},
            'val_metric_and_threshold_atol': TOLERANCE, 'confusion_and_partition_match': 'exact',
            'report_roles': list(ROLES), 'test_selection_for_training_or_thresholds': False}
    root.mkdir(parents=True, exist_ok=True)
    args = _parser().parse_args(grouped_validation_arguments(root, sources, device, datasets, seeds, smoke=smoke)
                                + ['--portable-detector', 'binary_swa', '--threshold-insufficient-policy', 'disable'])
    with _output_lock(root, filename='.reserved_test_lock'):
        plan_path = root / 'plan.json'
        if plan_path.exists() and _read(plan_path) != plan:
            raise ValueError('Source, reference or configuration changed; use a fresh output')
        if not plan_path.exists() and any(p.name != '.reserved_test_lock' for p in root.iterdir()):
            raise ValueError('Use an empty output folder for a new run')
        _write(plan_path, plan)
        complete = root / 'complete.json'
        if complete.exists():
            receipt = _read(complete)
            if receipt['artifacts'] != _bindings(root, receipt['artifacts']):
                raise ValueError('Completed reserved TEST artifacts changed')
            return receipt
        cases, files = [], ['plan.json']
        for dataset in datasets:
            data = _synthetic(dataset, 'grouped') if smoke else load_revision_data(dataset, sources, split_protocol='grouped')
            reference_data = baseline['datasets'][dataset] if baseline else None
            if reference_data and _digest(data.audit) != reference_data['audit_sha256']:
                raise ValueError(f'{dataset} raw data or grouped partition audit differs from the reference')
            base = root / dataset
            base.mkdir(exist_ok=True)
            _write(base / 'data_audit.json', data.audit)
            files.append(f'{dataset}/data_audit.json')
            for seed in seeds:
                folder = base / f'seed_{seed}'
                folder.mkdir(exist_ok=True)
                saved = folder / 'reserved_result.json'
                print(f'{dataset} | seed {seed} | {"verify saved case" if saved.exists() else "replay VAL, then score TEST"}',
                      flush=True)
                if saved.exists():
                    c = _read(saved)
                    if (c['dataset'], c['seed']) != (dataset, seed) or c['artifacts'] != _bindings(folder, c['artifacts']):
                        raise ValueError(f'Invalid saved case in {folder}')
                else:
                    expected = reference_data['cases'][str(seed)] if reference_data else None
                    c = _case(data, dataset, seed, args, folder, expected)
                cases.append(c)
                files.extend(f'{dataset}/seed_{seed}/{name}' for name in ['reserved_result.json', *c['artifacts']])
            del data
        files.extend(_tables(root, cases))
        receipt = {'status': 'completed', 'scope': plan['scope'], 'cases': len(cases), 'artifacts': _bindings(root, files)}
        _write(complete, receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--reference', type=Path, help='Optional completed primary run; default uses the manuscript reference')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--dataset', choices=DATASETS, nargs='+')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    output = args.out
    if output is None:
        parent = ROOT / 'outputs' / 'reserved_test'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=datetime.now().strftime('run_%Y%m%d_%H%M%S_'), dir=parent))
    print(f'Reserved TEST output: {output.resolve()}', flush=True)
    datasets = args.dataset or ([DATASETS[0]] if args.smoke else DATASETS)
    result = run_reserved_test(output, reference=args.reference, data_root=args.data_root, device=args.device,
                               datasets=datasets, smoke=args.smoke)
    print(f"Completed {result['cases']} cases ({result['scope']}).", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
