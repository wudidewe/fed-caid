"""Plot the grouped benchmark, subtype results and measured training times."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import get_font_names
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import pandas as pd
from experiments.figure_export import save_figure


DATASETS = ('CIC-IoV-2024', 'Car-Hacking', 'CIC-IDS-2017', 'CIC-UNSW-NB15')
METHODS = ('shared_forest', 'local_catboost', 'fedavg_5')
METHOD_LABELS = ('FedCAID', 'Local CatBoost', 'Full weight FedAvg')
COLORS = ('#176795', '#BD661D', '#496359')
MARKERS = ('o', 'D', 's')
STAGES = ('FedAvg updates', 'Local fine tuning', 'Forest fit and save')
STYLE = {
    'font.size': 9.2, 'axes.labelsize': 9.4, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'axes.edgecolor': '#455868', 'xtick.color': '#283c49',
    'ytick.color': '#283c49', 'text.color': '#223744', 'axes.labelcolor': '#223744',
    'axes.unicode_minus': False,
}


def draw_demo(report, output):
    """Show synthetic results separately so they cannot be mistaken for a paper figure."""
    scores = pd.read_csv(report / 'metrics_by_seed.csv')
    demo = scores.query("protocol == 'synthetic' and role == 'test' and route == 'uniform' and view == 'all'")
    values = demo.set_index('mode').loc[list(METHODS), 'macro_f1'].mul(100)
    output.mkdir(parents=True, exist_ok=True)
    values.to_csv(output / 'demo_macro_f1.csv', header=['macro_f1_pct'])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.45, 2.2), layout='constrained')
        ax.barh(METHOD_LABELS, values, color=COLORS, height=.56)
        for index, value in enumerate(values):
            ax.text(value + 1.5, index, f'{value:.2f}', va='center')
        ax.invert_yaxis()
        ax.set(xlim=(0, 115), xticks=[0, 25, 50, 75, 100], xlabel='Macro F1 (%)',
               title='Synthetic CPU example · Uniform test routing')
        ax.spines[['top', 'right']].set_visible(False)
        save_figure(fig, output, 'demo_macro_f1')


def _grouped_test(rows):
    return rows[(rows.protocol == 'grouped') & (rows.role == 'test')
                & (rows.route == 'uniform') & (rows.view == 'all')]


def _benchmark_table(rows, output):
    subset = rows[rows['mode'].isin(METHODS)]
    summary = subset.groupby(['dataset', 'mode']).agg(
        seeds=('seed', 'nunique'), mean=('macro_f1', 'mean'), sd=('macro_f1', 'std'),
        observed_classes=('observed_classes', 'first'), defined_classes=('defined_classes', 'first'))
    summary[['mean_pct', 'seed_sd_pp']] = 100 * summary[['mean', 'sd']]
    summary = summary.drop(columns=['mean', 'sd'])
    summary.to_csv(output / 'benchmark_macro_f1.csv')
    return summary


def _benchmark(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.68))
    fig.subplots_adjust(left=.028, right=.915, top=.745, bottom=.185, wspace=.37)
    handles = [Line2D([], [], color=color, ls='', marker=mark, ms=5.1, label=label)
               for color, mark, label in zip(COLORS, MARKERS, METHOD_LABELS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.005), ncol=3,
               frameon=False, columnspacing=1.65, handletextpad=.35, handlelength=1.1, fontsize=9.4)
    for ax, title, names in zip(axes, ('(A) Vehicle CAN', '(B) Network flows'), (DATASETS[:2], DATASETS[2:])):
        ax.set_title(title, loc='left', pad=5, fontsize=10.4, fontweight='bold')
        ax.set(xlim=(-2, 103), ylim=(0, 8), xticks=[0, 25, 50, 75, 100], yticks=[])
        ax.tick_params(axis='x', length=2.6, labelsize=8.7, pad=2)
        ax.set_xlabel('Macro F1 (%)', labelpad=2)
        ax.spines[['top', 'left', 'right']].set_visible(False)
        for index, name in enumerate(names):
            top = 7.57 - index * 3.8
            label = name
            if name in DATASETS[:2]:
                info = summary.loc[(name, 'shared_forest')]
                label += f'   {info.observed_classes:.0f}/{info.defined_classes:.0f} classes'
            ax.text(0, top, label, ha='left', va='center', fontsize=8.9)
            for n, (method, color, mark) in enumerate(zip(METHODS, COLORS, MARKERS)):
                row = summary.loc[(name, method)]
                y = top - .82 - .84 * n
                ax.errorbar(row.mean_pct, y, xerr=row.seed_sd_pp, fmt=mark, color=color, ecolor=color,
                            linewidth=1, capsize=2.55, capthick=1, markersize=4.4, clip_on=False)
                ax.text(1.025, y, f'{row.mean_pct:.2f}', transform=ax.get_yaxis_transform(),
                        va='center', ha='left', fontsize=8.7, color=color, clip_on=False)
    save_figure(fig, output, 'Figure_2_benchmark')


def _subtype_table(report, output):
    classes = pd.read_csv(report / 'forest_class_outcomes.csv')
    rows = classes[(classes.dataset == 'CIC-UNSW-NB15') & (classes.protocol == 'grouped')
                   & (classes.route == 'uniform') & (classes.view == 'all')
                   & (classes['mode'] == 'shared_forest') & (classes.class_id != 0)]
    rows = rows.sort_values('support_min', ascending=False)
    rows.to_csv(output / 'nb15_attack_subtypes.csv', index=False)
    return rows


def _subtypes(rows, output):
    count = len(rows)
    fig = plt.figure(figsize=(6.45, 3))
    ax = fig.add_axes([.37, .165, .393, .71])
    ax.set(xlim=(-3, 103), xticks=[0, 25, 50, 75, 100], ylim=(-.55, count-.45), yticks=[])
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.spines['bottom'].set_bounds(0, 100)
    ax.tick_params(axis='x', length=2.8, labelsize=8.6, pad=2)
    ax.set_xlabel('Precision or recall (%)', labelpad=2.6)
    for x, head, align in [(.020, 'Attack subtype', 'left'), (.318, 'Support', 'right'),
                           (.855, 'Precision', 'right'), (.985, 'Recall', 'right')]:
        fig.text(x, .952, head, ha=align, va='center', fontsize=9.5, fontweight='bold')
    for x, mark, color in zip((.731, .899), MARKERS, COLORS):
        fig.add_artist(Line2D([x], [.952], transform=fig.transFigure, marker=mark,
                              markersize=4.8, ls='none', color=color))
    for n, row in enumerate(rows.itertuples()):
        y = count - 1 - n
        yy = .165 + .71 * (y + .55) / (count + .1)
        fig.text(.020, yy, row.class_name, ha='left', va='center', fontsize=9.25)
        fig.text(.318, yy, f'{row.support_min:,}', ha='right', va='center', fontsize=9.2)
        for score, mark, color, offset, x in zip((row.precision_mean_pct, row.recall_mean_pct),
                                                MARKERS, COLORS, (.105, -.105), (.855, .985)):
            ax.plot(score, y + offset, marker=mark, color=color, ms=4.8, ls='none')
            fig.text(x, yy, f'{score:.2f}', ha='right', va='center', fontsize=9.2, color=color)
    save_figure(fig, output, 'Figure_3_subtypes')


def _training_and_costs(run, output):
    timings, costs = [], []
    cases = json.loads((run / 'plan.json').read_text(encoding='utf8'))['cases']
    for protocol, dataset, seed in cases:
        folder = run / protocol / dataset / f'seed{seed}'
        case = json.loads((folder / 'complete.json').read_text(encoding='utf8'))
        network = pd.read_csv(folder / 'communication.csv').set_index('mode').loc['fedavg_5']
        costs.append(dict(protocol=protocol, dataset=dataset, seed=seed,
            preprocessing_sample_mb=network.pooled_preprocessing_sample_feature_bytes / 1e6,
            three_rounds_mb=network.logical_model_bytes_schedule / 1e6,
            forests_mb=case['logical_forest_bytes_all_peer_deliveries'] / 1e6,
            counts_bytes=case['logical_prior_counts_uplink_bytes'] + case['logical_pooled_counts_downlink_bytes'],
            case_minutes=case['full_case_seconds'] / 60))
        if protocol == 'grouped':
            train = pd.read_csv(folder / 'training.csv').groupby('family').seconds.sum()
            forests = pd.read_csv(folder / 'forest_fit.csv')
            stages = (train['fedavg'], train['personalization'],
                      forests.loc[forests.kind.eq('shared'), 'fit_and_save_seconds'].sum())
            timings.extend(dict(dataset=dataset, seed=seed, stage=stage, seconds=seconds)
                           for stage, seconds in zip(STAGES, stages))

    costs = pd.DataFrame(costs)
    costs.to_csv(output / 'costs_by_seed.csv', index=False)
    costs.drop(columns='seed').groupby(['protocol', 'dataset']).mean().to_csv(output / 'table_s6_costs.csv')
    timings = pd.DataFrame(timings)
    timings.to_csv(output / 'training_time_by_seed.csv', index=False)
    summary = timings.groupby(['dataset', 'stage']).agg(
        seeds=('seed', 'nunique'), mean_seconds=('seconds', 'mean'), sample_sd_seconds=('seconds', 'std'))
    summary.to_csv(output / 'training_time_summary.csv')
    return summary


def _training_plot(summary, output):
    fig = plt.figure(figsize=(16.2 / 2.54, 6.25 / 2.54), facecolor='white')
    left, bottom, width, height = .230, .225, .387, .582
    ax = fig.add_axes([left, bottom, width, height])
    # Keep the paper's 1 s to 1,000 s scale, extending it for faster or slower hardware.
    positive_lower = (summary.mean_seconds - summary.sample_sd_seconds)
    lower = min(1., positive_lower[positive_lower > 0].min(), summary.mean_seconds.min())
    upper = max(1000., (summary.mean_seconds + summary.sample_sd_seconds).max())
    ticks = [10. ** power for power in range(math.floor(math.log10(lower)), math.ceil(math.log10(upper)) + 1)]
    ax.set(xscale='log', xlim=(.94 * ticks[0], 1.05 * ticks[-1]), ylim=(-.46, 3.46), yticks=[])
    ax.set_xticks(ticks, [f'{t:,g}' for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_bounds(ticks[0], ticks[-1])
    ax.tick_params(axis='x', labelsize=9.2, length=3, pad=3)
    ax.set_xlabel('Time (s, log₁₀ scale)', labelpad=4, fontsize=9.6)
    ax.grid(axis='x', color='#d7dee2', lw=.45, zorder=0)
    fig.text(.009, .885, 'Dataset', fontsize=9.4, fontweight='bold', va='center')
    fig.text(left+width*.5, .885, 'Time by stage', ha='center', va='center', fontsize=9.4, fontweight='bold')
    centers = (.687, .812, .931)
    for x, label, color, mark in zip(centers, ('FedAvg\nupdates', 'Local fine\ntuning', 'Forest fit\nand save'),
                                      COLORS, MARKERS):
        fig.add_artist(Line2D([x-.052], [.890], transform=fig.transFigure, marker=mark,
                              markersize=4.2, linestyle='none', color=color))
        fig.text(x+.010, .890, label, fontsize=8.9, va='center', ha='center', linespacing=.97, fontweight='bold')
    for i, dataset in enumerate(DATASETS):
        y = 3 - i
        yy = bottom + height * (y+.46) / 3.92
        fig.text(.009, yy, dataset, fontsize=9.5, va='center')
        for stage, x, offset, color, mark in zip(STAGES, centers, (.20, 0, -.20), COLORS, MARKERS):
            row = summary.loc[(dataset, stage)]
            ax.errorbar(row.mean_seconds, y+offset, xerr=row.sample_sd_seconds, fmt=mark, color=color,
                        ecolor=color, markersize=4.6, capsize=2, linewidth=1, capthick=.9, zorder=3)
            fig.text(x+.032, yy, f'{row.mean_seconds:.2f}', fontsize=9.5, ha='right', va='center', color=color)
    save_figure(fig, output, 'Figure_4_training_cost')


def _can_confusion_matrices(run, cases, output):
    """Sum the five matched TEST confusion matrices in dataset class order."""
    for dataset, filename in zip(DATASETS[:2], ('table_s11_iov_confusion.csv',
                                               'table_s12_car_hacking_confusion.csv')):
        counts = []
        for seed in sorted(cases.loc[cases.dataset.eq(dataset), 'seed'].unique()):
            file = run / 'grouped' / dataset / f'seed{seed}' / 'uniform' / 'confusion.csv'
            all_rows = pd.read_csv(file)
            counts.append(_grouped_test(all_rows).loc[lambda r: r['mode'].eq('shared_forest')])
        combined = pd.concat(counts, ignore_index=True)
        labels = combined[['true_id', 'true_class']].drop_duplicates().set_index('true_id').sort_index()
        matrix = combined.pivot_table(index='true_id', columns='predicted_id', values='count', aggfunc='sum')
        matrix = matrix.reindex(index=labels.index, columns=labels.index).rename(
            index=labels.true_class.to_dict(), columns=labels.true_class.to_dict())
        matrix.to_csv(output / filename, index_label='true_class')


def generate_publication_figures(run: Path, output: Path):
    """Generate Figures 2 to 4 and numeric sources for Tables S6, S11, S12 and S13."""
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = run / 'report'
    main = _grouped_test(pd.read_csv(report / 'metrics_by_seed.csv'))
    _can_confusion_matrices(run, main, output)
    intervals = _grouped_test(pd.read_csv(report / 'paired_intervals.csv'))
    paired = intervals[(intervals.candidate == 'shared_forest') & (intervals.cohort == 'seeds_42_46')
                       & intervals.reference.isin(['local_catboost', 'fedavg_5'])
                       & intervals.metric.isin(['macro_f1', 'far', 'fnr'])]
    paired.to_csv(output / 'table_s13_paired_references.csv', index=False)
    benchmark = _benchmark_table(main, output)
    subtypes = _subtype_table(report, output)
    times = _training_and_costs(run, output)
    installed_fonts = set(get_font_names())
    font = next(name for name in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if name in installed_fonts)
    with plt.rc_context({**STYLE, 'font.family': font}):
        _benchmark(benchmark, output)
        _subtypes(subtypes, output)
        with plt.rc_context({'font.size': 9.3, 'axes.linewidth': .65, 'xtick.color': '#223744'}):
            _training_plot(times, output)
