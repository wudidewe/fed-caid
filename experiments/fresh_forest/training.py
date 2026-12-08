"""Fit the dual head detector and each CAL operating point from the raw data."""

from argparse import Namespace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.unified_pilot_calibration import fallback_policy
from src.utils import empirical_alarm_threshold
from src.experiment_config import DATASET_PARAMETERS
from src.exploratory_personalization import GLOBAL, _split_cal, _train
from src.revision_baseline import _predict
from src.revision_report import write_csv
from src.revision_run import allocate_clients
from src.revision_temporal import load_temporal_data
from src.revision_v12 import _write
from src.unified_forest_main_data import ForestMainData, _positions_hash, load_main_data


CLIENTS = 3
ALPHA = 0.8
PRIVATE = 'local_private_7'


def _predict_state(state, raw, args, n_classes):
    model, transform = state
    try:
        return _predict(model.to(args.device), transform, raw, n_classes, args.device, args.batch_size)
    finally:
        model.cpu()


def make_locks(fitted, data, args):
    """Fit the private and global alarm cutoffs on this run's benign CAL holdout."""
    locks, donor_scores = {}, []
    for family, key in ((PRIVATE, PRIVATE), ('global', GLOBAL)):
        thresholds = []
        for state, (raw, labels) in zip(fitted[key], data.cal, strict=True):
            benign = raw[labels == 0]
            probabilities = _predict_state(state, benign, args, len(data.names))
            cutoff, _ = empirical_alarm_threshold(
                probabilities, np.zeros(len(benign), dtype=np.int64), args.target_far,
                args.threshold_floor, min_benign_rows=0, insufficient_policy='disable',
            )
            thresholds.append(cutoff)
            if family == 'global':
                donor_scores.append(np.clip(probabilities[:, 1:].sum(axis=1), 0, 1))
        locks[family] = thresholds
    locks['policy'] = fallback_policy(donor_scores, target=args.target_far)
    return locks


def load_case_data(project, dataset, seed, protocol='grouped'):
    project = Path(project)
    if protocol == 'grouped':
        return load_main_data(project, dataset, seed, clients=CLIENTS, alpha=ALPHA)
    if protocol not in ('temporal', 'temporal_purged') or dataset != 'CIC-UNSW-NB15':
        raise ValueError('The temporal experiment requires CIC-UNSW-NB15.')
    source = load_temporal_data(project / 'dataset', purge_exact=True)
    parts = source.parts
    allocation = {role: (None, parts[role][1]) for role in ('train', 'cal', 'val')}
    allocation['test'] = (None, range(len(parts['test'][1])))
    allocation['test_label_skew'] = (None, parts['test'][1])
    roster, repairs = allocate_clients(allocation, len(source.names), CLIENTS, ALPHA, seed)
    cal_split, cal_audit = _split_cal(parts, roster, DATASET_PARAMETERS[dataset]['cal_fit_fraction'], seed)
    train_rows = [member['train'] for member in roster]
    cal_rows = [member['cal'][holdout] for member, (_, holdout) in zip(roster, cal_split, strict=True)]
    val_stream = np.random.SeedSequence(seed).spawn(len(allocation) + 2)[-1]
    val_order = np.random.default_rng(val_stream).permutation(len(parts['val'][1]))
    routes = {
        'val': {'uniform': list(np.array_split(val_order, CLIENTS)), 'label_skew': [m['val'] for m in roster]},
        'test': {'uniform': [m['test'] for m in roster], 'label_skew': [m['test_label_skew'] for m in roster]},
    }
    train_x, train_y = parts['train']
    cal_x, cal_y = parts['cal']
    train = [(train_x[rows], train_y[rows]) for rows in train_rows]
    cal = [(cal_x[rows], cal_y[rows]) for rows in cal_rows]
    audit = dict(source.audit, dataset=dataset, seed=seed, clients=CLIENTS, alpha=ALPHA,
                 ordered_classes=list(source.names), ordered_features=list(source.features),
                 allocation_minimum_size_repairs=repairs, calibration_split=cal_audit,
                 train_rows_per_client=[len(rows) for rows in train_rows],
                 cal_holdout_rows_per_client=[len(rows) for rows in cal_rows],
                 train_client_positions_sha256=[_positions_hash(rows) for rows in train_rows],
                 cal_holdout_client_positions_sha256=[_positions_hash(rows) for rows in cal_rows],
                 train_class_support_by_client=[np.bincount(y, minlength=len(source.names)).tolist() for _, y in train],
                 cross_role_exact_overlap=source.audit['exact_feature_audit']['cross_role_exact_overlap'],
                 routing={role: {name: {'uses_evaluation_labels': name == 'label_skew',
                                        'rows_per_client': [len(i) for i in assignments],
                                        'client_positions_sha256': [_positions_hash(i) for i in assignments]}
                                 for name, assignments in views.items()} for role, views in routes.items()})
    return ForestMainData(list(source.names), list(source.features), train, cal,
                          {role: parts[role] for role in ('val', 'test')}, routes, audit)


def fit_case(project, dataset, seed, device, case, protocol='grouped'):
    """Learn all detector weights, preprocessors and calibration values in this run."""
    case = Path(case)
    case.mkdir(parents=True, exist_ok=True)
    settings = dict(DATASET_PARAMETERS[dataset], clients=CLIENTS, alpha=ALPHA, dataset=dataset,
                    device=device, seed=seed, detector_objective='prior_adjusted', tabm_binary_head='binary')
    args = Namespace(**settings)
    start = perf_counter()
    _write(case / 'case.json', dict(dataset=dataset, seed=seed, split_protocol=protocol, settings=settings,
                                   initialization='new seeded models fitted on TRAIN for this case',
                                   calibration='original scalar rule computed on this case CAL holdout'))
    print(f'Loading {dataset}, {protocol}, seed {seed} from dataset sources', flush=True)
    data = load_case_data(project, dataset, seed, protocol)
    _write(case / 'data_audit.json', data.audit)
    print(f'{dataset} seed {seed}, training rows per client: {[len(y) for _, y in data.train]}', flush=True)
    fitted, history, comm = _train(data.train, len(data.names), args, fit_common_local=False)
    write_csv(case / 'training.csv', history)
    write_csv(case / 'communication.csv', comm)
    torch.save(fitted, case / 'networks.pt')
    locks = make_locks(fitted, data, args)
    _write(case / 'calibration.json', locks)
    _write(case / 'train_complete.json', dict(dataset=dataset, seed=seed, split_protocol=protocol,
                                             elapsed_seconds=perf_counter() - start))
    return data, fitted, locks, args
