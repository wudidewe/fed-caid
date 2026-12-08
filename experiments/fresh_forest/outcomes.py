"""Describe held-out errors, low-support classes and scope sensitivity after the fresh run."""

from pathlib import Path

import pandas as pd


SHARED = 'shared_forest'
MATCHED = 'matched_local_forest'
KEYS = ['protocol', 'dataset', 'route', 'view']


def _heldout(folder, name):
    rows = pd.read_csv(folder / name)
    return rows.loc[rows.role.eq('test')].copy()


def _alarms(folder):
    rates = _heldout(folder, 'client_rates_by_seed.csv')
    rates = rates[rates['mode'].eq(SHARED)]
    flips = _heldout(folder, 'paired_changes_by_seed.csv')
    flips = flips[flips.reference.eq(MATCHED)].groupby(KEYS).alarm_changes.sum()
    records = []
    for key, cases in rates.groupby(KEYS):
        observed = cases.dropna(subset=['far'])
        worst = observed.loc[observed.far.idxmax()] if len(observed) else None
        records.append(dict(zip(KEYS, key), seeds=cases.seed.nunique(),
            client_seed_pairs=len(cases), pairs_with_benign=len(observed), pairs_above_1pct=int(observed.far.gt(.01).sum()),
            worst_far_pct=100*worst.far if worst is not None else None,
            worst_far_client=int(worst.client) if worst is not None else None,
            worst_far_seed=int(worst.seed) if worst is not None else None,
            worst_false_alarms=int(worst.false_alarms) if worst is not None else None,
            worst_benign_support=int(worst.benign_rows) if worst is not None else None,
            shared_vs_matched_alarm_changes=int(flips.loc[key])))
    return pd.DataFrame(records)


def _class_outcomes(folder):
    classes = _heldout(folder, 'per_class_by_seed.csv')
    classes = classes[classes.dataset.isin(['CIC-IDS-2017', 'CIC-UNSW-NB15']) & classes['mode'].isin([SHARED, MATCHED])]
    group = KEYS + ['class_id', 'class_name', 'mode']
    out = classes.groupby(group, as_index=False).agg(seeds=('seed', 'nunique'), support_min=('support', 'min'),
            support_max=('support', 'max'), predicted_mean=('predicted', 'mean'), correct_mean=('correct', 'mean'),
            precision_mean_pct=('precision', 'mean'), recall_mean_pct=('recall', 'mean'), f1_mean_pct=('f1', 'mean'))
    cols = ['precision_mean_pct', 'recall_mean_pct', 'f1_mean_pct']
    out[cols] *= 100
    return out


def _views(metrics):
    both = metrics.loc[metrics['mode'].isin([SHARED, MATCHED])]
    pairs = both.pivot(index=KEYS + ['seed'], columns='mode', values='macro_f1').reset_index()
    pairs['shared_minus_matched_pp'] = 100 * (pairs[SHARED] - pairs[MATCHED])
    pairs['shared_pct'] = 100 * pairs[SHARED]
    return pairs.groupby(KEYS, as_index=False).agg(seeds=('seed', 'nunique'), shared_macro_f1_pct=('shared_pct', 'mean'),
                          shared_minus_matched_pp=('shared_minus_matched_pp', 'mean'))


def _historical_comparison(metrics, archive):
    """Descriptive pairing of the complete systems using equal grouped role, route, seed, view and support."""
    cols = ['dataset', 'seed', 'role', 'route', 'view', 'mode']
    rates = ['accuracy', 'weighted_f1', 'macro_f1', 'far', 'fnr']
    supports = ['rows', 'benign_rows', 'attack_rows', 'observed_classes']
    old = _heldout(archive, 'metrics_by_seed.csv')
    old = old[old['mode'].eq(SHARED)]
    new = metrics[(metrics.protocol == 'grouped') & metrics['mode'].eq(SHARED)]
    joined = new[cols + rates + supports].merge(old[cols + rates + supports], on=cols,
                                               suffixes=('_fresh', '_archived'), validate='one_to_one')
    if len(joined) != len(new) or any(not joined[s + '_fresh'].eq(joined[s + '_archived']).all() for s in supports):
        raise ValueError('The archived grouped scores do not cover the same test supports and seeds.')
    for m in rates:
        joined[m + '_change_pp'] = 100 * (joined[m + '_fresh'] - joined[m + '_archived'])
    return joined


def summarize_outcomes(run_dir, archived_report=None):
    folder = Path(run_dir) / 'report'
    metrics = _heldout(folder, 'metrics_by_seed.csv')
    alarms = _alarms(folder)
    scope = _views(metrics)
    classes = _class_outcomes(folder)
    for name, frame in [('client_alarm_outcomes', alarms), ('forest_class_outcomes', classes), ('test_views', scope)]:
        frame.to_csv(folder / (name + '.csv'), index=False)
    if archived_report is not None:
        comparison = _historical_comparison(metrics, Path(archived_report))
        comparison.to_csv(folder / 'retrospective_grouped_comparison.csv', index=False)
    text = ['# Held-out forest diagnostics', '', '## Receiving clients', '',
            '| Protocol | Dataset | Seeds | Client and seed pairs above 1% FAR | Highest FAR (%) | Shared vs matched alarm flips |',
            '|---|---|---:|---:|---:|---:|']
    for row in alarms.query("route == 'uniform' and view == 'all'").itertuples():
        worst = 'undefined' if pd.isna(row.worst_far_pct) else f'{row.worst_far_pct:.4f}'
        text.append(f'| {row.protocol} | {row.dataset} | {row.seeds} | {row.pairs_above_1pct}/{row.pairs_with_benign} '
                    f'| {worst} | {row.shared_vs_matched_alarm_changes} |')
    text.extend(['', 'The table uses all held-out records with uniform receiver routing. A receiver needs benign TEST records '
        'to contribute a false alarm rate. The 1% value is a calibration target.', '', '## Class and input coverage', '',
        'The file `forest_class_outcomes.csv` gives mean precision, recall and F1 for every IDS2017 and NB15 class, '
        'including classes without test support. Support is the range of true counts per seed. The same input can recur '
        'across seeds, so these counts are not summed across runs.', '', 'The file `test_views.csv` gives the all-row and '
        'unique-input macro F1 and its paired change against the same-alarm local forest, for both receiver routings.'])
    if archived_report is not None:
        text.extend(['', 'The retrospective CSV pairs two complete training runs by dataset, seed, routing and TEST view. '
                     'It is a descriptive comparison with the archived balanced forest. The matched local arm within the '
                     'fresh experiment isolates the contribution of exchanging forests.'])
    path = folder / 'OUTCOMES.md'
    path.write_text('\n'.join(text) + '\n', encoding='utf-8')
    return path
