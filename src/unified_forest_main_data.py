"""Assemble the four grouped roles and matched client routings for the forest benchmark."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .experiment_config import DATASET_PARAMETERS
from .exploratory_personalization import ALPHA, CLIENTS, _split_cal
from .revision_data import load_revision_data
from .revision_run import allocate_clients


def _positions_hash(rows):
    return sha256(np.ascontiguousarray(rows, dtype='<i8')).hexdigest()


@dataclass(frozen=True)
class ForestMainData:
    names: list
    features: list
    train: list
    cal: list
    evaluation: dict
    routes: dict
    audit: dict


def load_main_data(project: Path, dataset: str, seed: int, *, clients=CLIENTS, alpha=ALPHA) -> ForestMainData:
    """Use all grouped TRAIN rows and evaluate on the original grouped VAL and TEST roles."""
    if dataset not in DATASET_PARAMETERS or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Expected a registered dataset and an unsigned 32-bit seed')
    data = load_revision_data(dataset, Path(project) / 'dataset', split_protocol='grouped')
    parts, source = data.parts, data.audit
    names, features = list(data.names), list(data.features)
    overlaps = source['exact_feature_audit']['cross_role_exact_overlap']
    if any(pair['unique_shared_inputs'] for pair in overlaps.values()):
        raise ValueError('The main grouped roles share exact feature vectors')

    # Keep the existing first four role streams. The canonical TEST route only receives a length.
    # The extra label-skew TEST view has its own RNG and is solely a retrospective sensitivity.
    allocation = {role: (None, parts[role][1]) for role in ('train', 'cal', 'val')}
    allocation['test'] = (None, range(len(parts['test'][1])))
    allocation['test_label_skew'] = (None, parts['test'][1])
    roster, repairs = allocate_clients(allocation, len(names), clients, alpha, seed)
    # The next spawned stream is distinct from the common class proportions and all five roles.
    val_seed = np.random.SeedSequence(seed).spawn(len(allocation) + 2)[-1]
    val_order = np.random.default_rng(val_seed).permutation(len(parts['val'][1]))
    routes = {
        'val': {'uniform': list(np.array_split(val_order, clients)), 'label_skew': [r['val'] for r in roster]},
        'test': {'uniform': [r['test'] for r in roster], 'label_skew': [r['test_label_skew'] for r in roster]},
    }

    split, cal_audit = _split_cal(parts, roster, DATASET_PARAMETERS[dataset]['cal_fit_fraction'], seed)
    train_rows = [r['train'] for r in roster]
    cal_rows = [r['cal'][positions[1]] for r, positions in zip(roster, split, strict=True)]
    train_x, train_y = parts['train']
    cal_x, cal_y = parts['cal']
    routing = {}
    for role, views in routes.items():
        n = len(parts[role][1])
        routing[role] = {}
        for name, assignments in views.items():
            indices = np.concatenate(assignments)
            if len(indices) != n or not np.array_equal(np.sort(indices), np.arange(n)):
                raise ValueError(f'{role} {name} did not assign each evaluation row exactly once')
            routing[role][name] = {
                'rows_per_client': [len(a) for a in assignments],
                'client_positions_sha256': [_positions_hash(a) for a in assignments],
                'uses_evaluation_labels': name == 'label_skew',
            }
    audit = {
        'dataset': dataset, 'seed': seed, 'clients': clients, 'alpha': alpha,
        'split_protocol': source['split_protocol'], 'evaluation_scope': source['evaluation_scope'],
        'external_captures': source['external_captures'], 'ordered_classes': names, 'ordered_features': features,
        'source_recipe_sha256': source['source_recipe_sha256'], 'source_files_sha256': source['source_files_sha256'],
        'source_identity_sha256_by_role': source['source_identity_sha256_by_role'],
        'role_rows': source['role_rows'], 'role_class_support': source['role_class_support'],
        'cross_role_exact_overlap': overlaps, 'within_role_repeats': source['exact_feature_audit']['within_role_repeats'],
        'evaluation_row_policy': 'All original grouped VAL and TEST rows, including repeated inputs within each role.',
        'routing_scope': 'Uniform uses only role length. Label-skew uses held-out labels solely to simulate '
                         'client assignment with the same sampled class proportions used for TRAIN. Models and thresholds use TRAIN '
                         'and CAL and are shared by both evaluation views.',
        'allocation_minimum_size_repairs': repairs,
        'train_rows_per_client': [len(r) for r in train_rows],
        'train_client_positions_sha256': [_positions_hash(r) for r in train_rows],
        'train_class_support_by_client': [np.bincount(train_y[r], minlength=len(names)).tolist() for r in train_rows],
        'cal_holdout_rows_per_client': [len(r) for r in cal_rows],
        'cal_holdout_client_positions_sha256': [_positions_hash(r) for r in cal_rows],
        'calibration_split': cal_audit, 'routing': routing,
    }
    return ForestMainData(names, features, [(train_x[r], train_y[r]) for r in train_rows],
                          [(cal_x[r], cal_y[r]) for r in cal_rows],
                          {role: parts[role] for role in ('val', 'test')}, routes, audit)
