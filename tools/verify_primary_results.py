"""Recalculate the primary reviewer checks from a complete fresh-forest result directory."""

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t


DATASETS = ('CIC-IoV-2024', 'Car-Hacking', 'CIC-IDS-2017', 'CIC-UNSW-NB15')
CASES = {('grouped', name, seed) for name in DATASETS for seed in range(42, 47)}
CASES.add(('temporal', 'CIC-UNSW-NB15', 42))
FORMAL = ('shared_forest', 'matched_local_forest', 'private_local_forest', 'fedavg_5', 'local_catboost')
MODES = (*FORMAL, 'matched_local_tuned', 'shared_uncorrected', 'local_uncorrected', 'tabm')
METRICS = ['accuracy', 'macro_f1', 'macro_f1_support30', 'weighted_f1', 'far', 'fnr']
INDEX = ['protocol', 'dataset', 'seed', 'role', 'route', 'view', 'mode']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_case(folder, name):
    protocol, dataset, seed = name
    done, audit = read(folder / 'complete.json'), read(folder / 'data_audit.json')
    require((done['protocol'], done['dataset'], done['seed']) == name, 'case identity')
    require(audit['clients'] == 3 and audit['alpha'] == .8, 'client settings')
    overlaps = audit['cross_role_exact_overlap']
    expected_pairs = {f'{a}:{b}' for a, b in itertools.combinations(('train', 'cal', 'val', 'test'), 2)}
    require(set(overlaps) == expected_pairs and all(v['unique_shared_inputs'] == 0 for v in overlaps.values()),
            'exact TRAIN/CAL/VAL/TEST overlaps')
    repeats = audit.get('within_role_repeats') or audit['exact_feature_audit']['within_role_repeats']
    sizes = {'all': audit['role_rows']['test'],
             'unique_unseen': repeats['test']['distinct_inputs'] - done['ambiguous_feature_groups_excluded']}
    require((done['raw_test_rows'], done['unique_test_rows']) == tuple(sizes.values()), 'evaluation row totals')
    if protocol == 'temporal':
        windows = audit['observed_role_time_min_max']
        require(audit['temporal_exact_purge']['enabled'] and windows['test'][0] > windows['val'][1],
                'purged later-day TEST')

    budgets = pd.read_csv(folder / 'communication.csv').set_index('mode')
    private_bytes = budgets.loc['local_private_7', ['communication_rounds', 'logical_model_bytes_per_round',
                                'logical_model_bytes_schedule', 'final_global_delivery_bytes_if_sent_separately',
                                'shared_transform_and_ple_distribution_bytes', 'pooled_preprocessing_sample_feature_bytes']]
    native = read(folder / 'local_catboost' / 'fit.json')
    require(private_bytes.eq(0).all() and native['exchanged_bytes'] == 0, 'zero-exchange private controls')
    require(budgets.loc['fedavg_5', 'communication_rounds'] == 3, 'FedAvg rounds')
    lock = read(folder / 'gammas.json')
    validation = pd.read_csv(folder / 'gamma_validation.csv', float_precision='round_trip')
    require(lock['role'] == 'uniform VAL' and set(lock['selected']) == {'shared', 'local', 'private'},
            'prior selection scope')
    val_n = audit['routing']['val']['uniform']['rows_per_client']
    for mode, chosen in lock['selected'].items():
        require(len(chosen) == 3, f'{mode} receiver selections')
        for receiver, gamma in enumerate(chosen):
            grid = validation.loc[validation['mode'].eq(mode) & validation.client.eq(receiver)].sort_values('gamma')
            require(grid.gamma.tolist() == lock['grid'] and grid.val_rows.eq(val_n[receiver]).all(),
                    f'{mode} receiver {receiver} VAL candidates')
            best = grid.loc[grid.macro_f1.eq(grid.macro_f1.max()), 'gamma']
            require(gamma == (best.iloc[0] if len(best) else 0.), f'{mode} receiver {receiver} VAL selection')

    raw_tables = []
    for route in ('uniform', 'label_skew'):
        folder_route = folder / route
        roster = audit['routing']['test'][route]
        require(sum(roster['rows_per_client']) == sizes['all'] and roster['uses_evaluation_labels'] ==
                (route == 'label_skew'), f'{route} receiver assignment')
        scores = pd.read_csv(folder_route / 'metrics.csv')
        require(scores[INDEX[:5]].drop_duplicates().values.tolist() == [[protocol, dataset, seed, 'test', route]],
                f'{route} result identity')
        require(set(zip(scores.view, scores['mode'])) == set(itertools.product(sizes, MODES)) and
                not scores.duplicated(['view', 'mode']).any(), f'{route} comparison coverage')
        require((scores.rows == scores.view.map(sizes)).all(), f'{route} evaluated row counts')
        changes = pd.read_csv(folder_route / 'paired_changes.csv')
        matched = changes.loc[changes.reference.eq('matched_local_forest') & changes.candidate.eq(FORMAL[0])]
        require(sorted(matched.view) == sorted(sizes) and matched.alarm_changes.eq(0).all() and
                matched.rows.eq(matched.view.map(sizes)).all(), f'{route} matched binary alarms')
        confusion = pd.read_csv(folder_route / 'confusion.csv')
        indexed = scores.set_index(['view', 'mode'])
        for key, group in confusion.groupby(['view', 'mode']):
            matrix = group.pivot(index='true_id', columns='predicted_id', values='count').to_numpy()
            support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
            f1 = np.divide(2 * matrix.diagonal(), support + predicted, out=np.zeros(len(support)),
                           where=(support + predicted) > 0)
            supported, regular = support > 0, support >= 30
            expected = [matrix.trace() / matrix.sum(), f1[supported].mean() if supported.sum() >= 2 else np.nan,
                        f1[regular].mean() if regular.sum() >= 2 else np.nan, np.average(f1, weights=support),
                        matrix[0, 1:].sum() / support[0] if support[0] else np.nan,
                        matrix[1:, 0].sum() / support[1:].sum() if support[1:].sum() else np.nan]
            observed = indexed.loc[key, METRICS].to_numpy(dtype=float)
            require(matrix.sum() == sizes[key[0]] and np.allclose(expected, observed, rtol=0, atol=1e-12, equal_nan=True),
                    f'{route} {key} confusion-derived scores')
        require(confusion.groupby(['view', 'mode']).ngroups == len(scores), f'{route} confusion coverage')
        raw_tables.append(scores)
    return pd.concat(raw_tables, ignore_index=True)


def verify_intervals(scores, report):
    groups = ['protocol', 'dataset', 'role', 'route', 'view']
    base = scores.set_index(groups + ['seed', 'mode'])[METRICS]
    shared = base.xs(FORMAL[0], level='mode')
    rows = []
    for reference in MODES[1:]:
        delta = (shared - base.xs(reference, level='mode')) * 100
        for first, label in ((42, 'seeds_42_46'), (43, 'seeds_43_46')):
            subset = delta.loc[delta.index.get_level_values('seed') >= first].reset_index()
            long = subset.melt(id_vars=groups, value_vars=METRICS, var_name='metric')
            stat = long.groupby(groups + ['metric']).value.agg(n='count', mean_pp='mean', seed_sd_pp='std')
            radius = t.ppf(.975, stat.n - 1) * stat.seed_sd_pp / np.sqrt(stat.n.where(stat.n > 1))
            rows.append(stat.assign(ci95_low_pp=stat.mean_pp - radius, ci95_high_pp=stat.mean_pp + radius,
                                    reference=reference, candidate=FORMAL[0], cohort=label).reset_index())
    keys = groups + ['metric', 'reference', 'candidate', 'cohort']
    derived = pd.concat(rows).set_index(keys).sort_index()
    published = pd.read_csv(report / 'paired_intervals.csv').set_index(keys).sort_index()
    require(derived.index.equals(published.index) and np.allclose(derived, published[derived.columns],
            equal_nan=True, rtol=0, atol=1e-10), 'paired seed counts, differences and Student t intervals')
    return {'summary_rows': len(derived), 'defined_95pct_intervals': int(derived.ci95_low_pp.notna().sum()),
            'rows_without_a_seed_interval': int(derived.ci95_low_pp.isna().sum())}


def compare_reference(scores, reference, run=None):
    key = ['protocol', 'dataset', 'seed', 'mode']
    def primary(frame):
        return frame.query("role == 'test' and route == 'uniform' and view == 'all'").set_index(key)[METRICS]

    def magnitude(current, earlier):
        signed = (current - earlier).to_numpy(dtype=float) * 100
        finite = np.isfinite(signed)
        max_delta = float(np.nanmax(np.abs(signed))) if finite.any() else None
        largest = None
        if max_delta is not None and max_delta > 1e-10:
            i, j = np.unravel_index(np.nanargmax(np.abs(signed)), signed.shape)
            _, dataset, seed, mode = current.index[i]
            largest = dict(dataset=dataset, seed=int(seed), mode=mode, metric=current.columns[j],
                           current_pct=float(current.iloc[i, j]) * 100, prior_pct=float(earlier.iloc[i, j]) * 100,
                           signed_change_pp=float(signed[i, j]))
        return dict(matched_rows=len(current), finite_score_pairs=int(finite.sum()),
                    changed_score_pairs_over_1e_minus_10_pp=int((np.abs(signed) > 1e-10).sum()),
                    defined_status_changes=int((current.isna() != earlier.isna()).sum().sum()),
                    maximum_absolute_change_pp=max_delta, largest_change=largest)

    new = primary(scores)
    prior = primary(pd.read_csv(reference / 'report' / 'metrics_by_seed.csv'))
    common = new.index.intersection(prior.index)
    report = {'current_only_rows': len(new.index.difference(prior.index)),
              'reference_only_rows': len(prior.index.difference(new.index)), 'protocols': {}}
    if run is not None:
        audits = []
        for protocol, dataset, seed in sorted(common.droplevel('mode').unique()):
            suffix = Path(protocol) / dataset / f'seed{int(seed)}' / 'data_audit.json'
            record = dict(protocol=protocol, dataset=dataset, seed=int(seed))
            if (run / suffix).is_file() and (reference / suffix).is_file():
                a, b = read(run / suffix), read(reference / suffix)
                record.update(
                    uniform_test_route_hashes_match=(a['routing']['test']['uniform']['client_positions_sha256'] ==
                                                     b['routing']['test']['uniform']['client_positions_sha256']),
                    test_source_identity_matches=(a['source_identity_sha256_by_role']['test'] ==
                                                  b['source_identity_sha256_by_role']['test']),
                    role_class_support_matches={role: a['role_class_support'][role] == b['role_class_support'][role]
                                                for role in ('train', 'cal', 'val', 'test')})
            else:
                record['audit_available'] = False
            audits.append(record)
        report['case_audits'] = audits
    for protocol in ('grouped', 'temporal'):
        observed = common[common.get_level_values('protocol') == protocol]
        a, b = new.loc[observed], prior.loc[observed]
        grouped = magnitude(a, b)
        grouped['by_model'] = {}
        for mode in sorted(set(observed.get_level_values('mode'))):
            mask = observed.get_level_values('mode') == mode
            grouped['by_model'][mode] = magnitude(a.loc[mask], b.loc[mask])
        report['protocols'][protocol] = grouped
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('--reference', type=Path, help='Prior complete result to compare descriptively')
    cli.add_argument('--output-dir', type=Path, help='Destination for both verification files (default: RUN/report)')
    args = cli.parse_args(argv)
    run, out = args.run.resolve(), (args.output_dir or args.run / 'report').resolve()
    report = run / 'report'
    errors, tables = [], []
    for name in sorted(CASES):
        protocol, dataset, seed = name
        try:
            tables.append(verify_case(run / protocol / dataset / f'seed{seed}', name))
        except (KeyError, ValueError, OSError, IndexError) as exc:
            errors.append(f'{protocol}/{dataset}/seed{seed}: {exc}')
    result = dict(run=str(run), expected_cases=len(CASES), verified_cases=len(tables), errors=errors)
    out.mkdir(parents=True, exist_ok=True)
    try:
        progress = read(run / 'progress.json')
        plan = list(map(tuple, read(run / 'plan.json')['cases']))
        require(len(plan) == len(CASES) and set(plan) == CASES, 'registered case matrix')
        require(progress['status'] == 'complete' and progress['total'] == progress['completed'] == len(CASES),
                'final run completion')
        if not errors:
            scores = pd.concat(tables, ignore_index=True)
            source = scores.set_index(INDEX)[METRICS].sort_index()
            saved = pd.read_csv(report / 'metrics_by_seed.csv').set_index(INDEX).sort_index()
            require(source.index.equals(saved.index) and np.allclose(source, saved[METRICS], equal_nan=True, rtol=0,
                    atol=1e-12), 'published metrics versus individual cases')
            result['paired_seed_comparisons'] = verify_intervals(scores, report)
            result['case_checks'] = {
                'confusion_derived_metric_rows': len(scores),
                'cross_role_exact_overlap': 'All six role pairs have zero shared exact inputs in every case.',
                'gamma_selection': 'Uniform VAL scores reproduce each smallest maximizing exponent for all three receiver policies.',
                'private_exchange': 'The private detector reports zero exchange and pooled preprocessing bytes; native CatBoost reports zero exchange.',
                'matched_binary_alarms': 'Shared and matched local forests have zero alarm changes on both routings and both views.',
                'unique_view': 'Row counts match distinct TEST inputs after excluding conflicting labels.',
            }
            formal = scores.query("route == 'uniform' and view == 'all'").loc[lambda s: s['mode'].isin(FORMAL)]
            compact = formal.groupby(['protocol', 'dataset', 'mode'])[METRICS].mean().mul(100).add_suffix('_pct')
            compact.insert(0, 'seeds', formal.groupby(['protocol', 'dataset', 'mode']).seed.nunique())
            compact['macro_f1_seed_sd_pp'] = formal.groupby(['protocol', 'dataset', 'mode']).macro_f1.std() * 100
            compact.to_csv(out / 'formal_comparison.csv')
            if args.reference:
                result['reference'] = str(args.reference.resolve())
                result['descriptive_comparison'] = compare_reference(scores, args.reference, run)
    except (KeyError, ValueError, OSError, IndexError) as exc:
        errors.append(str(exc))
    result['passed'] = not errors
    status = out / 'reviewer_verification.json'
    status.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(f'{len(tables)}/{len(CASES)} cases verified; {"PASS" if not errors else "FAIL"}: {status}')
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
