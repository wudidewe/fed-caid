"""Export reviewer evidence from saved grouped or temporal decisions without fitting a model."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .experiment_config import DATASETS
from .revision_report import score, summarize, write_csv
from .revision_reserved_test import METRICS, MODES, REFERENCE, ROLES, _digest, _verify_replay
from .revision_v12 import _bindings, _hash, _read, _write

COMPARISONS = ((MODES[0], MODES[1]), (MODES[1], MODES[2]), (MODES[0], MODES[2]))
CONTRAST_NAMES = ('local_minus_base', 'federated_minus_local', 'federated_minus_base')
SUPPORT_TIERS = (
    ('absent_0', 0, 0),
    ('rare_1_29', 1, 29),
    ('low_30_99', 30, 99),
    ('moderate_100_999', 100, 999),
    ('abundant_1000_plus', 1000, float('inf')),
)
PRIVATE = 'private_DO_NOT_UPLOAD'
CASE_ARTIFACTS = ('val_replay.json', f'{PRIVATE}/val_decisions.npz', f'{PRIVATE}/test_decisions.npz')
FINAL_TABLES = (
    'metrics_by_seed.csv',
    'per_class.csv',
    'decision_changes.csv',
    'metrics_summary.csv',
    'paired_intervals.csv',
)
IDENTITY = ('run_status', 'protocol', 'dataset', 'seed', 'role')
PAIR_KEY = ('run_status', 'protocol', 'dataset', 'role', 'from_mode', 'to_mode', 'contrast', 'metric')
FIELDS = {
    'case_progress': ('run_status', 'protocol', 'dataset', 'seed', 'case_status', 'case_sha256', 'validation_gate'),
    'metrics_by_seed': (
        *IDENTITY,
        'mode',
        'rows',
        'observed_classes',
        'defined_classes',
        'accuracy',
        'macro_f1',
        'weighted_f1',
        'balanced_accuracy',
        'far',
        'fnr',
        'ece',
        'alert_rate',
    ),
    'class_support': (*IDENTITY, 'class', 'support'),
    'per_class': (*IDENTITY, 'mode', 'class', 'support', 'predicted', 'precision', 'recall', 'f1'),
    'support_tier_summary': (
        *IDENTITY, 'mode', 'support_tier', 'class_count', 'classes', 'true_rows', 'correct_subtype_rows',
        'class_mean_recall', 'row_weighted_recall', 'min_class_recall', 'supported_zero_recall_classes',
    ),
    'paired_by_seed': (*PAIR_KEY, 'seed', 'delta_pp'),
    'paired_intervals': (
        *PAIR_KEY, 'verified_seeds', 'planned_seeds', 'seeds_with_metric',
        'mean_delta_pp', 'seed_sd_pp', 'ci95_low_pp', 'ci95_high_pp', 'interval_status',
    ),
    'decision_transitions': (
        *IDENTITY,
        'from_mode',
        'to_mode',
        'rows',
        'alarms',
        'alarm_changes',
        'subtype_changes',
        'wrong_to_correct',
        'correct_to_wrong',
        'wrong_to_other_wrong',
        'fraction_of_alarms_changed',
    ),
    'subtype_change_cells': (*IDENTITY, 'from_mode', 'to_mode', 'true_class', 'from_class', 'to_class', 'rows'),
    'false_alarm_destinations': (
        *IDENTITY,
        'mode',
        'class',
        'class_support',
        'benign_rows',
        'all_false_alarms',
        'false_alarms_to_class',
        'share_of_all_false_alarms',
        'false_alarms_to_unsupported',
        'unsupported_share_of_all_false_alarms',
    ),
}


def _fraction(n, d):
    return float(n / d) if d else 'NA'


def _support_tier_rows(identity, mode, classes, matrix):
    """Summarize attack classes with each class and each labeled record weighted in turn."""
    for tier, low, high in SUPPORT_TIERS:
        matched = [(i, c) for i, c in enumerate(classes) if i > 0 and low <= c['support'] <= high]
        recalls = [c['recall'] for _, c in matched if c['support'] > 0]
        true_rows = sum(c['support'] for _, c in matched)
        correct = sum(matrix[i][i] for i, _ in matched)
        yield {
            **identity, 'mode': mode, 'support_tier': tier, 'class_count': len(matched),
            'classes': ' | '.join(c['class'] for _, c in matched), 'true_rows': true_rows,
            'correct_subtype_rows': correct, 'class_mean_recall': _fraction(sum(recalls), len(recalls)),
            'row_weighted_recall': _fraction(correct, true_rows),
            'min_class_recall': min(recalls) if recalls else 'NA',
            'supported_zero_recall_classes': sum(r == 0 for r in recalls) if recalls else 'NA',
        }


def _paired_tables(tables, seeds):
    by_view = defaultdict(lambda: defaultdict(dict))
    for row in tables['metrics_by_seed']:
        by_view[row['run_status'], row['protocol'], row['dataset'], row['role']][row['seed']][row['mode']] = row
    for (status, protocol, dataset, role), observed in by_view.items():
        for (before, after), contrast in zip(COMPARISONS, CONTRAST_NAMES, strict=True):
            for metric in METRICS:
                key = dict(zip(PAIR_KEY, (status, protocol, dataset, role, before, after, contrast, metric), strict=True))
                deltas = []
                for seed in seeds:
                    if seed not in observed:
                        continue
                    left, right = (observed[seed][mode][metric] for mode in (before, after))
                    delta = None if 'NA' in (left, right) else right - left
                    deltas.append(delta)
                    tables['paired_by_seed'].append({**key, 'seed': seed, 'delta_pp': 100 * delta if delta is not None else 'NA'})
                stats = summarize(deltas, bounds=(-1, 1))
                if len(observed) != len(seeds):
                    interval_status = 'incomplete_seed_set'
                elif stats['seeds_with_metric'] != len(seeds):
                    interval_status = 'undefined_metric'
                elif len(seeds) < 2:
                    interval_status = 'single_seed'
                else:
                    interval_status = 'complete'
                summary = {**key, 'verified_seeds': len(observed), 'planned_seeds': len(seeds),
                           'seeds_with_metric': stats['seeds_with_metric'], 'interval_status': interval_status}
                for target, source in (('mean_delta_pp', 'mean'), ('seed_sd_pp', 'seed_sd'),
                                       ('ci95_low_pp', 'ci95_low'), ('ci95_high_pp', 'ci95_high')):
                    value = stats[source]
                    if source.startswith('ci95') and interval_status != 'complete':
                        value = None
                    summary[target] = 100 * value if value is not None else 'NA'
                tables['paired_intervals'].append(summary)


def _artifact(source, relative, bindings, expected=None):
    path = (source / relative).resolve()
    if not path.is_relative_to(source):
        raise ValueError(f'Artifact resolves outside the source run: {relative}')
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'SHA256 mismatch: {relative}')
    bindings[relative] = digest
    return data


def _transitions(rows, identity, arrays, labels, names, pairs):
    for before, after in COMPARISONS:
        left, right = arrays[before], arrays[after]
        n = len(labels)
        alerts = int(np.count_nonzero(left > 0))
        alarm_flips = int(np.count_nonzero((left > 0) != (right > 0)))
        changed = left != right
        changes = int(np.count_nonzero(changed))
        archived = pairs[identity['role'], before, after]
        if alarm_flips or (n, alerts, alarm_flips, changes) != tuple(
            archived[k] for k in ('rows', 'alarms', 'alarm_changes', 'subtype_changes')
        ):
            raise ValueError('Paired decisions differ from the fixed-alarm case receipt')
        actual, old, new = labels[changed], left[changed], right[changed]
        improved = int(np.count_nonzero(new == actual))
        worsened = int(np.count_nonzero(old == actual))
        keys = {**identity, 'from_mode': before, 'to_mode': after}
        rows['decision_transitions'].append(
            {
                **keys,
                'rows': n,
                'alarms': alerts,
                'alarm_changes': alarm_flips,
                'subtype_changes': changes,
                'wrong_to_correct': improved,
                'correct_to_wrong': worsened,
                'wrong_to_other_wrong': changes - improved - worsened,
                'fraction_of_alarms_changed': _fraction(changes, alerts),
            }
        )
        if changes:
            cells, counts = np.unique(np.column_stack((actual, old, new)), axis=0, return_counts=True)
            for (true, a, b), count in zip(cells, counts, strict=True):
                rows['subtype_change_cells'].append(
                    {
                        **keys,
                        'true_class': names[true],
                        'from_class': names[a],
                        'to_class': names[b],
                        'rows': int(count),
                    }
                )


def _role_rows(tables, identity, source_arrays, selection, audit, evaluations, pairs):
    role = identity['role']
    arrays = {key: source_arrays[key][selection] for key in ('actual', 'alarm_probability', *MODES)}
    truth = arrays['actual']
    names = [r['class'] for r in evaluations[role, MODES[0]]['per_class']]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError('Invalid class map')
    for mode in MODES:
        archived = evaluations[role, mode]
        metrics, classes, matrix = score(truth, arrays[mode], arrays['alarm_probability'], names)
        if (
            archived['matrix'] != matrix
            or archived['per_class'] != classes
            or not all(
                metrics[k] == archived['metrics'][k]
                or (
                    metrics[k] is not None
                    and archived['metrics'][k] is not None
                    and abs(metrics[k] - archived['metrics'][k]) <= 1e-12
                )
                for k in metrics
            )
        ):
            raise ValueError(f'Saved predictions differ from evaluation for {identity}/{mode}')
        supports = {r['class']: r['support'] for r in classes}
        tables['per_class'].extend(
            {**identity, 'mode': mode, **{k: 'NA' if v is None else v for k, v in row.items()}}
            for row in classes
        )
        tables['support_tier_summary'].extend(_support_tier_rows(identity, mode, classes, matrix))
        if mode == MODES[0]:
            if not audit.get('synthetic_only'):
                expected = (
                    audit['exact_feature_audit']['test_exact_input_unseen_deduplicated']
                    if role == 'test_unique_unseen'
                    else audit['role_class_support'][role]
                )
                if expected != supports:
                    raise ValueError(f'Class support differs from the data audit: {role}')
            tables['class_support'].extend(
                {**identity, 'class': name, 'support': n} for name, n in supports.items()
            )
        tables['metrics_by_seed'].append(
            {**identity, 'mode': mode, **{k: v if v is not None else 'NA' for k, v in metrics.items()}}
        )
        all_false = sum(matrix[0][1:])
        unsupported = sum(matrix[0][i] for i, name in enumerate(names[1:], 1) if not supports[name])
        for i, name in enumerate(names[1:], 1):
            tables['false_alarm_destinations'].append(
                {
                    **identity,
                    'mode': mode,
                    'class': name,
                    'class_support': supports[name],
                    'benign_rows': sum(matrix[0]),
                    'all_false_alarms': all_false,
                    'false_alarms_to_class': matrix[0][i],
                    'share_of_all_false_alarms': _fraction(matrix[0][i], all_false),
                    'false_alarms_to_unsupported': unsupported,
                    'unsupported_share_of_all_false_alarms': _fraction(unsupported, all_false),
                }
            )
    _transitions(tables, identity, arrays, truth, names, pairs)


def _case_rows(source, prefix, bindings, tables, identity, audit, expected):
    case = json.loads(_artifact(source, prefix + 'reserved_result.json', bindings))
    if (case['dataset'], case['seed']) != (identity['dataset'], identity['seed']) or set(
        case['artifacts']
    ) != set(CASE_ARTIFACTS):
        raise ValueError(f'Invalid case identity or artifact set: {prefix}')

    def case_artifact(name):
        return _artifact(source, prefix + name, bindings, case['artifacts'][name])

    replay = json.loads(case_artifact('val_replay.json'))
    if replay['status'] != 'matched':
        raise ValueError(f'VAL replay gate failed: {prefix}')
    if expected is not None:
        if replay['reference_sha256'] != _digest(expected):
            raise ValueError(f'VAL reference digest differs: {prefix}')
        _verify_replay(expected, replay)
    _case_decisions(case, case_artifact, tables, identity, audit, prefix)


def _case_decisions(case, case_artifact, tables, identity, audit, prefix):
    evaluations = {(r['role'], r['mode']): r for r in case['evaluations']}
    pairs = {(r['role'], r['from_mode'], r['to_mode']): r for r in case['paired_decision_changes']}
    if (
        set(evaluations) != {(r, m) for r in ROLES for m in MODES}
        or len(evaluations) != len(case['evaluations'])
        or set(pairs) != {(r, a, b) for r in ROLES for a, b in COMPARISONS}
        or len(pairs) != len(case['paired_decision_changes'])
    ):
        raise ValueError(f'Case has duplicate or missing evaluations: {prefix}')
    for role in ('val', 'test'):
        with np.load(BytesIO(case_artifact(f'{PRIVATE}/{role}_decisions.npz')), allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in ('actual', 'alarm_probability', *MODES)}
            _role_rows(tables, {**identity, 'role': role}, arrays, slice(None), audit, evaluations, pairs)
            if role == 'test':
                mask = saved['unique_unseen']
                if mask.dtype != np.bool_ or mask.shape != arrays['actual'].shape:
                    raise ValueError(f'Invalid unique unseen input mask: {prefix}')
                _role_rows(
                    tables, {**identity, 'role': 'test_unique_unseen'}, arrays, mask, audit, evaluations, pairs
                )


def run_review_evidence(source, output):
    """Export verified decisions to a new directory. Grouped runs can also be inspected mid-run."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output) or output.exists():
        raise ValueError('Choose a new output directory separate from the source run')
    bindings = {}
    plan = json.loads(_artifact(source, 'plan.json', bindings))
    if plan.get('protocol') == 'temporal_purged':
        return _export_temporal(source, output, plan, bindings)
    datasets, seeds = plan['datasets'], plan['seeds']
    if (
        plan['schema'] != 1
        or plan['report_roles'] != list(ROLES)
        or plan['test_selection_for_training_or_thresholds'] is not False
        or not datasets
        or len(set(datasets)) != len(datasets)
        or set(datasets) - set(DATASETS)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) != int or s < 0 for s in seeds)
    ):
        raise ValueError('Invalid reserved TEST plan')
    expected = {(d, s): f'{d}/seed_{s}/' for d in datasets for s in seeds}
    present = {p.relative_to(source).as_posix() for p in source.glob('*/seed_*/reserved_result.json')}
    if present - {path + 'reserved_result.json' for path in expected.values()}:
        raise ValueError('Found a result outside the registered plan')
    complete = source / 'complete.json'
    final_bytes = complete.read_bytes() if complete.is_file() else None
    receipt = json.loads(final_bytes) if final_bytes is not None else None
    if receipt is not None and (
        receipt['status'] != 'completed'
        or receipt['cases'] != len(expected)
        or receipt['scope'] != plan['scope']
        or len(present) != len(expected)
    ):
        raise ValueError('Inconsistent completed run receipt')
    status = 'complete' if receipt is not None else 'partial'
    published = None
    if plan['reference_origin'].startswith('manuscript '):
        published = _read(REFERENCE)
        if _digest(published) != plan['reference_sha256']:
            raise ValueError('The published VAL reference digest differs from the source plan')
    tables = {name: [] for name in FIELDS}
    for dataset in datasets:
        checks = published['datasets'][dataset] if published is not None else None
        audit = None
        for seed in seeds:
            prefix = expected[dataset, seed]
            relative = prefix + 'reserved_result.json'
            identity = {'run_status': status, 'protocol': 'grouped', 'dataset': dataset, 'seed': seed}
            if relative in present:
                if audit is None:
                    audit = json.loads(_artifact(source, dataset + '/data_audit.json', bindings))
                    if checks is not None and _digest(audit) != checks['audit_sha256']:
                        raise ValueError(f'Data audit differs from the manuscript reference: {dataset}')
                _case_rows(
                    source,
                    prefix,
                    bindings,
                    tables,
                    identity,
                    audit,
                    checks['cases'][str(seed)] if checks else None,
                )
                case_status = 'verified'
            else:
                case_status = 'incomplete' if (source / prefix).is_dir() else 'not_started'
            tables['case_progress'].append(
                {
                    **identity,
                    'case_status': case_status,
                    'case_sha256': bindings.get(relative, 'NA'),
                    'validation_gate': 'matched' if relative in present else 'NA',
                }
            )
    if receipt is not None:
        for name in FINAL_TABLES:
            _artifact(source, name, bindings)
        if bindings != receipt['artifacts']:
            raise ValueError('Final complete.json bindings differ from verified source artifacts')
        bindings['complete.json'] = sha256(final_bytes).hexdigest()
        if _hash(complete) != bindings['complete.json']:
            raise ValueError('Final run receipt changed during export')
    if _hash(source / 'plan.json') != bindings['plan.json']:
        raise ValueError('Source plan changed during export')
    summary = {
        'schema': 2,
        'status': status,
        'planned_cases': len(expected),
        'verified_cases': len(present),
        'smoke': plan['smoke'],
        'source_scope': plan['scope'],
        'source_reference': plan['reference_origin'],
        'source': str(source),
        'source_sha256': bindings,
        'published_val_reference_checked': published is not None,
        'final_run_receipt_verified': receipt is not None,
    }
    return _publish(output, tables, summary, seeds)


def _export_temporal(source, output, plan, bindings):
    from . import revision_temporal_dual as temporal
    from .revision_temporal_reference import REFERENCE as temporal_reference
    from .revision_temporal_reference import verify_reference_audit

    seeds = list(temporal.SEEDS)
    if (plan['schema'] != 1 or plan['dataset'] != temporal.DATASET or plan['seeds'] != seeds
            or plan['roles'] != list(ROLES) or plan['modes'] != list(MODES)
            or plan['test_used_for_selection'] is not False or plan['external_capture'] is not False
            or plan['earlier_role_exact_input_purge'] is not True or plan['detector'] != 'binary_swa'
            or plan['alarm_rule'] != 'local_scalar_cal'
            or plan['historical_single_output_reference_sha256'] != _hash(temporal_reference)):
        raise ValueError('Invalid dual head temporal plan')
    final = json.loads(_artifact(source, 'complete.json', bindings))
    audit = json.loads(_artifact(source, 'data_audit.json', bindings))
    verify_reference_audit(audit)
    if final['status'] != 'completed' or final['scope'] != plan['scope'] or final['cases'] != len(seeds):
        raise ValueError('Incomplete temporal run')
    tables = {name: [] for name in FIELDS}
    dataset = plan['dataset']
    for seed in seeds:
        prefix = f'seed_{seed}/'
        folder = source / prefix
        case = temporal._load_case(folder, seed, bindings['plan.json'], bindings['data_audit.json'])
        receipt = json.loads(_artifact(source, prefix + 'case.complete.json', bindings))
        for name in ('temporal_result.json', 'temporal_lock.json'):
            _artifact(source, prefix + name, bindings, receipt['artifacts'][name])

        def case_artifact(name):
            return _artifact(source, prefix + name, bindings, receipt['artifacts'][name])

        identity = {'run_status': 'complete', 'protocol': plan['protocol'], 'dataset': dataset, 'seed': seed}
        _case_decisions(case, case_artifact, tables, identity, audit, prefix)
        tables['case_progress'].append({
            **identity, 'case_status': 'verified', 'case_sha256': bindings[prefix + 'temporal_result.json'],
            'validation_gate': 'temporal development replay',
        })
    for name in temporal.TABLES:
        _artifact(source, name, bindings)
    if ({k: v for k, v in bindings.items() if k != 'complete.json'} != final['artifacts']
            or _hash(source / 'complete.json') != bindings['complete.json']
            or _hash(source / 'plan.json') != bindings['plan.json']):
        raise ValueError('Final temporal receipt differs from verified artifacts')
    summary = {
        'schema': 2, 'status': 'complete', 'planned_cases': len(seeds), 'verified_cases': len(seeds),
        'smoke': False, 'source_scope': plan['scope'], 'source_reference': 'archived NB15 time split and client roster',
        'source': str(source), 'source_sha256': bindings, 'published_val_reference_checked': False,
        'temporal_reference_audit_checked': True, 'final_run_receipt_verified': True,
    }
    return _publish(output, tables, summary, seeds, ('revision_temporal_dual.py', 'revision_temporal_reference.py'))


def _publish(output, tables, summary, seeds, extra_sources=()):
    _paired_tables(tables, seeds)
    summary['exporter_source_sha256'] = _bindings(
        Path(__file__).parent,
        ('revision_review_evidence.py', 'revision_reserved_test.py', 'revision_report.py', 'revision_v12.py',
         *extra_sources),
    )
    summary['metric_units'] = 'Fractions except paired differences, which use percentage points. NA means undefined.'
    summary['support_tiers'] = (
        'Attack classes are grouped by true support within each role and seed. Class mean gives equal weight to '
        'each supported class. Row weighted recall divides correct attack subtype predictions by all true rows '
        'in the tier, including missed alarms. Absent classes and empty tiers have undefined recall.'
    )
    summary['paired_interval_method'] = (
        'Two sided 95% Student t intervals across paired seeds on a fixed population. Positive values mean a '
        'larger metric for the to_mode. Intervals require all planned seeds with defined paired metrics.'
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.review_export_', dir=output.parent) as tmp:
        staged = Path(tmp) / 'report'
        staged.mkdir()
        for name, fields in FIELDS.items():
            write_csv(staged / (name + '.csv'), tables[name], fields)
        summary['outputs'] = _bindings(staged, (name + '.csv' for name in FIELDS))
        _write(staged / 'evidence_status.json', summary)
        if output.exists():
            raise FileExistsError(f'Output directory already exists: {output}')
        staged.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--source', type=Path, required=True, help='Grouped reserved TEST or complete dual head temporal run')
    parser.add_argument('--out', type=Path, required=True, help='New directory outside that run')
    args = parser.parse_args(argv)
    result = run_review_evidence(args.source, args.out)
    print(
        f"{result['status']}: verified {result['verified_cases']}/{result['planned_cases']} cases in {args.out.resolve()}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
