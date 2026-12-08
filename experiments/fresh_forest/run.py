"""Run the four-dataset forest experiment and the later-day NB15 evaluation from scratch."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from src import _iov_layout


PROJECT = _iov_layout.project_root(_iov_layout.__file__)
DATASETS = ('CIC-IoV-2024', 'CIC-UNSW-NB15', 'CIC-IDS-2017', 'Car-Hacking')
SEEDS = (42, 43, 44, 45, 46)


def save(path, values):
    path.write_text(json.dumps(values, indent=2), encoding='utf-8')


def run_case(run, dataset, seed, protocol, device, *, data=None):
    import numpy as np
    import torch
    from experiments.fresh_forest.training import fit_case

    case = run / protocol / dataset / f'seed{seed}'
    started = perf_counter()
    torch.set_num_threads(4)
    data, fitted, locks, args = fit_case(PROJECT, dataset, seed, device, case, protocol, data=data)
    from experiments.fresh_forest.external import fit_predict_external
    from experiments.fresh_forest.heads import fit_heads, predict_role, select_gammas
    from experiments.fresh_forest.report import record_predictions
    from src.data_splits import unique_positions

    print('Fitting unweighted forests and selecting gamma on uniform VAL', flush=True)
    heads = fit_heads(data, fitted, args, case)
    chosen = select_gammas(data, fitted, locks, args, heads, case)
    heads.val_cache.clear()
    print(f'Locked powers: {chosen}', flush=True)
    scoring_start = perf_counter()
    preds, _ = predict_role(data, fitted, locks, args, heads, chosen, 'test')
    scoring_seconds = perf_counter() - scoring_start
    forest_sizes = heads.sizes
    del heads, fitted
    if device == 'cuda':
        torch.cuda.empty_cache()
    external = fit_predict_external(data, seed, device, case)
    x_test, y_test = data.evaluation['test']
    unique, conflicts = unique_positions(x_test, y_test)
    for route, assignments in data.routes['test'].items():
        receivers = np.empty(len(y_test), dtype=np.int16)
        for client, rows in enumerate(assignments):
            receivers[rows] = client
        preds[route]['local_catboost'] = external[route]
        record_predictions(case, dataset, seed, protocol, route, y_test, receivers, unique, data.names, preds[route])
    clients = len(forest_sizes)
    count_size = len(data.names) - 1
    save(case / 'complete.json', dict(dataset=dataset, seed=seed, protocol=protocol,
         raw_test_rows=len(y_test), unique_test_rows=len(unique), ambiguous_feature_groups_excluded=conflicts,
         full_case_seconds=perf_counter()-started, matched_test_scoring_seconds=scoring_seconds,
         forest_serialized_bytes_per_sender=forest_sizes,
         logical_forest_bytes_all_peer_deliveries=(clients-1)*sum(forest_sizes),
         logical_prior_counts_uplink_bytes=clients*count_size*4,
         logical_pooled_counts_downlink_bytes=clients*count_size*8,
         prior_accounting='int32 per sender count, pooled int64 broadcast to each client; logical payload only'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New output directory for this run')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--case', nargs=3, metavar=('PROTOCOL', 'DATASET', 'SEED'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.case:
        protocol, dataset, seed = args.case
        run_case(args.out, dataset, int(seed), protocol, args.device)
        return
    import torch
    from experiments.fresh_forest.report import summarize
    from experiments.fresh_forest.outcomes import summarize_outcomes
    from experiments.fresh_forest.heads import GAMMAS, SETTINGS
    run = (args.out or PROJECT / 'outputs' / 'fresh_forest' / datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    run.mkdir(parents=True, exist_ok=False)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    cases = [('grouped', d, s) for s in SEEDS for d in DATASETS] + [('temporal', 'CIC-UNSW-NB15', 42)]
    save(run / 'plan.json', dict(cases=cases, device=device, versions={p: version(p) for p in
         ('numpy','scikit-learn','catboost','torch')}, initialized_from='new per-case training on source data',
         forest_settings=SETTINGS, gamma_grid=GAMMAS, primary_route='uniform', sensitivity_route='label_skew',
         selection='per receiver supported-class macro F1 on uniform VAL; ties choose smallest gamma'))
    print(f'Output: {run}', flush=True)
    for i, (protocol, dataset, seed) in enumerate(cases, 1):
        case = run / protocol / dataset / f'seed{seed}'
        case.mkdir(parents=True)
        record = dict(completed=i-1, total=len(cases), dataset=dataset, seed=seed, protocol=protocol)
        save(run / 'progress.json', dict(status='running', **record))
        print(f'[{i}/{len(cases)}] {protocol} / {dataset} / seed {seed}', flush=True)
        with (case / 'run.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', '-m', 'experiments.fresh_forest.run', '--case', protocol, dataset,
                                     str(seed), '--out', str(run), '--device', device], cwd=PROJECT,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            save(run / 'progress.json', dict(status='failed', exit_code=result.returncode, **record))
            raise RuntimeError(f'Case failed. See {case / "run.log"}')
    report = summarize(run)
    summarize_outcomes(run)
    save(run / 'progress.json', dict(status='complete', completed=len(cases), total=len(cases)))
    print(f'Completed {len(cases)} cases. Report: {report}', flush=True)


if __name__ == '__main__':
    main()
