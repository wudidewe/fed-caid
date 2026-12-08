"""Report paired decisions on the two test routings of the newly fitted models."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.revision_report import divide, write_csv


SHARED = 'shared_forest'
REFERENCES = ('matched_local_forest', 'matched_local_tuned', 'private_local_forest',
              'fedavg_5', 'local_catboost', 'shared_uncorrected', 'local_uncorrected', 'tabm')
METRICS = ('accuracy', 'macro_f1', 'macro_f1_support30', 'weighted_f1', 'far', 'fnr')
CASE_KEYS = ['protocol', 'dataset', 'seed', 'role', 'route', 'view']


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _alarm_rates(y, predicted):
    benign = y == 0
    rows = len(y)
    normal = int(benign.sum())
    false_alarms = int(np.count_nonzero(benign & (predicted > 0)))
    misses = int(np.count_nonzero(~benign & (predicted == 0)))
    return dict(rows=rows, benign_rows=normal, attack_rows=rows - normal,
                false_alarms=false_alarms, misses=misses, far=_rate(false_alarms, normal),
                fnr=_rate(misses, rows - normal))


def _metrics(cm):
    support, predicted, tp = cm.sum(axis=1), cm.sum(axis=0), cm.diagonal()
    precision = divide(tp, predicted)
    recall = divide(tp, support)
    f1 = divide(2 * tp, predicted + support)
    observed, regular = support > 0, support >= 30
    values = dict(observed_classes=int(observed.sum()), defined_classes=len(support),
                  classes_support30=int(regular.sum()), accuracy=_rate(tp.sum(), cm.sum()),
                  weighted_f1=_rate(np.dot(support, f1), support.sum()),
                  macro_f1=float(f1[observed].mean()) if observed.sum() >= 2 else None,
                  macro_f1_support30=float(f1[regular].mean()) if regular.sum() >= 2 else None)
    return values, support, predicted, precision, recall, f1


def record_predictions(case_dir, dataset, seed, protocol, route, y_true, client_ids,
                       unique_positions, class_names, predictions, *, role='test'):
    """Write one matched set of predictions. Class ID zero denotes benign traffic."""
    folder = Path(case_dir) / route if role == 'test' else Path(case_dir) / role / route
    folder.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=np.intp)
    clients = np.asarray(client_ids)
    if clients.shape != y_true.shape:
        raise ValueError('client_ids must contain the receiving client of each evaluated row')
    for name in ('matched_local_forest', 'matched_local_tuned', 'shared_uncorrected', 'local_uncorrected', 'tabm'):
        if name in predictions and SHARED in predictions:
            if np.any((predictions[SHARED] > 0) != (predictions[name] > 0)):
                raise ValueError(f'Binary alarms differ between {SHARED} and {name}')
    count = len(class_names)
    tables = {k: [] for k in ('metrics', 'per_class', 'confusion', 'client_rates', 'paired_changes')}
    ids = np.unique(clients)
    for view, subset in [('all', slice(None)), ('unique_unseen', unique_positions)]:
        y = y_true[subset]
        receiver = clients[subset]
        common = dict(dataset=dataset, seed=seed, protocol=protocol, role=role, route=route, view=view)
        shared = np.asarray(predictions[SHARED])[subset]
        for name, labels in predictions.items():
            pred = np.asarray(labels)[subset]
            cm = np.bincount(count * y + pred, minlength=count * count).reshape(count, count)
            values, support, predicted, precision, recall, f1 = _metrics(cm)
            meta = dict(**common, mode=name)
            tables['metrics'].append(dict(**meta, **values, **_alarm_rates(y, pred)))
            for i, cls in enumerate(class_names):
                tables['per_class'].append(dict(**meta, class_id=i, class_name=cls,
                    support=int(support[i]), predicted=int(predicted[i]), correct=int(cm[i, i]),
                    precision=precision[i] if predicted[i] or support[i] else None,
                    recall=recall[i] if support[i] else None, f1=f1[i] if support[i] else None))
                tables['confusion'].extend(dict(**meta, true_id=i, true_class=cls, predicted_id=j,
                    predicted_class=other, count=int(cm[i, j])) for j, other in enumerate(class_names))
            for client in ids:
                mask = receiver == client
                tables['client_rates'].append(dict(**meta, client=int(client), **_alarm_rates(y[mask], pred[mask])))
            if name != SHARED:
                both = (shared > 0) & (pred > 0)
                tables['paired_changes'].append(dict(**common, candidate=SHARED, reference=name, rows=len(y),
                    alarm_changes=int(np.count_nonzero((shared > 0) != (pred > 0))),
                    shared_alarm_rows=int(both.sum()), subtype_changes=int(np.count_nonzero(both & (shared != pred)))))
    for name, rows in tables.items():
        write_csv(folder / f'{name}.csv', rows)


def _statistics(frame, keys, unit):
    summaries = []
    for cohort, mask in [('seeds_42_46', frame.seed.between(42, 46)),
                         ('seeds_43_46', frame.seed.between(43, 46))]:
        rows = frame.loc[mask].melt(id_vars=keys, value_vars=METRICS, var_name='metric', value_name='value')
        if rows.empty:
            continue
        summary = rows.groupby(keys + ['metric'], sort=True).value.agg(['count', 'mean', 'std']).reset_index()
        summary = summary.rename(columns={'count': 'n', 'mean': f'mean_{unit}', 'std': 'seed_sd_pp'})
        summary[f'mean_{unit}'] *= 100
        summary.seed_sd_pp *= 100
        n = summary.n
        radius = np.full(len(n), np.nan)
        multi = n >= 2
        radius[multi] = t.ppf(.975, n[multi] - 1) * summary.seed_sd_pp[multi] / np.sqrt(n[multi])
        summary[f'ci95_low_{unit}'] = summary[f'mean_{unit}'] - radius
        summary[f'ci95_high_{unit}'] = summary[f'mean_{unit}'] + radius
        summary['cohort'] = cohort
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def summarize(run_dir, shared_method=SHARED, references=REFERENCES):
    """Aggregate the new run. Intervals quantify variation across seeds on fixed test traffic."""
    run_dir = Path(run_dir)
    files = sorted(path for path in run_dir.rglob('metrics.csv') if path.parent.name in ('uniform', 'label_skew'))
    if not files:
        raise ValueError(f'No scored cases in {run_dir}')
    report = run_dir / 'report'
    report.mkdir(exist_ok=True)
    metrics = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    metrics.to_csv(report / 'metrics_by_seed.csv', index=False)
    rows = metrics.loc[metrics['mode'].eq(shared_method), CASE_KEYS + list(METRICS)]
    controls = metrics.loc[metrics['mode'].isin(references)]
    pairs = controls.merge(rows, on=CASE_KEYS, suffixes=('_ref', '_shared'), validate='many_to_one')
    for name in METRICS:
        pairs[name] = pairs[name + '_shared'] - pairs[name + '_ref']
    pairs = pairs[CASE_KEYS + ['mode'] + list(METRICS)].rename(columns={'mode': 'reference'})
    pairs['candidate'] = shared_method
    seed_deltas = pairs.rename(columns={name: name + '_delta_pp' for name in METRICS}).copy()
    seed_deltas[[name + '_delta_pp' for name in METRICS]] *= 100
    seed_deltas.to_csv(report / 'paired_by_seed.csv', index=False)
    dims = [k for k in CASE_KEYS if k != 'seed']
    averages = _statistics(metrics, dims + ['mode'], 'pct')
    averages.to_csv(report / 'metrics_mean_sd.csv', index=False)
    intervals = _statistics(pairs, dims + ['candidate', 'reference'], 'pp')
    intervals.to_csv(report / 'paired_intervals.csv', index=False)
    for table in ('per_class', 'client_rates', 'paired_changes'):
        pd.concat([pd.read_csv(path.with_name(table + '.csv')) for path in files],
                  ignore_index=True).to_csv(report / (table + '_by_seed.csv'), index=False)
    primary = averages.query("role == 'test' and route == 'uniform' and view == 'all' and cohort == 'seeds_42_46'")
    primary = primary.loc[primary['mode'].eq(shared_method)]
    main = primary.pivot(index=['protocol', 'dataset'], columns='metric', values='mean_pct')
    sizes = primary.loc[primary.metric.eq('accuracy')].set_index(['protocol', 'dataset']).n
    lines = ['# Fresh evaluation', '', '## Uniform test routing', '',
             '| Protocol | Dataset | Seeds | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | FAR (%) | FNR (%) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for (protocol, dataset), row in main.iterrows():
        n = sizes.loc[protocol, dataset]
        vals = ' | '.join(f'{row[metric]:.3f}' if pd.notna(row[metric]) else 'undefined'
                          for metric in ('accuracy', 'macro_f1', 'weighted_f1', 'far', 'fnr'))
        lines.append(f'| {protocol} | {dataset} | {n} | {vals} |')
    if not intervals.empty:
        subset = intervals.query("role == 'test' and route == 'uniform' and view == 'all' and metric == 'macro_f1'")
        subset = subset[subset.reference.eq('matched_local_forest')]
        lines.extend(['', '## Increment due to forest sharing', '',
            'Both methods use the same binary alarms and the same prior exponent for each receiving client.', '',
            '| Protocol | Dataset | Seeds | Pairs | Shared minus local macro F1 (pp) | 95% interval (pp) |',
            '|---|---|---|---:|---:|---|'])
        for row in subset.itertuples():
            effect = f'{row.mean_pp:.3f}' if row.n else 'undefined'
            interval = f'[{row.ci95_low_pp:.3f}, {row.ci95_high_pp:.3f}]' if row.n >= 2 else 'unavailable'
            label = '42' if row.n == 1 and row.protocol != 'grouped' else row.cohort
            lines.append(f'| {row.protocol} | {row.dataset} | {label} | {row.n} | {effect} | {interval} |')
    lines.extend(['', 'Macro F1 averages classes with true support, including benign. The support sensitivity '
        'requires at least 30 true samples per class. Both means require at least two qualifying classes.',
        '', 'Intervals in paired_intervals.csv use differences between methods on the same seed, routing and rows. '
        'They summarize variation across training and routing seeds on the same source partition. '
        'A single temporal seed has no across-seed interval. Positive FAR or FNR differences mean higher error rates.',
        '', 'Case-level confusion matrices include all declared classes. Metrics and per-class scores '
        'in the by-seed tables are fractions. Aggregate scores are percentages and paired differences are percentage points.'])
    (report / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report
