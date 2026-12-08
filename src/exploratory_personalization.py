"""Grouped validation and optional frozen TEST of full-model FedAvg and local fine tuning."""

from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import math
import time

import numpy as np
import torch

from . import utils as core
from .experiment_config import DATASET_PARAMETERS
from .revision_baseline import _epoch_schedule, _pooled_train_sample, _predict, _train_client
from .revision_cal_split import InfeasibleDesign, cal_group_splits
from .revision_data import load_revision_data
from .revision_iov_binary import make_binary_alarm_model
from .revision_report import score, write_csv
from .revision_run import _roster_hash, allocate_clients
from .revision_v12 import _bindings, _hash, _output_lock, _write


DATASET = 'CIC-UNSW-NB15'
SEED = 42
CLIENTS = 5
ALPHA = 0.3
PREPROCESS_ROWS = 65_536
FINETUNE_EPOCHS = 2
GLOBAL = 'fedavg_5'
PERSONAL = 'fedavg_personal_7'
INHERITED = 'fedavg_personal_7_inherited_cal'
FILES = (
    'plan.json', 'data_audit.json', 'training.csv', 'communication.csv', 'cal_lock.json',
    'summary.csv', 'by_client.csv', 'per_class.csv', 'contrasts.csv',
)
TEST_FILES = ('test_audit.json', 'confusion.csv', 'summary_test.csv', 'by_client_test.csv',
              'per_class_test.csv', 'confusion_test.csv', 'contrasts_test.csv')


def _split_cal(parts, roster, fraction, seed):
    x, y = parts['cal']
    try:
        return cal_group_splits(x, y, roster, fraction, seed)
    except InfeasibleDesign as exc:
        # Some clients may own one group. This detector fits on TRAIN alone, so
        # empty local CAL-fit partitions are valid. Keep every CAL group intact.
        reason = str(exc)
    all_rows = np.arange(len(y), dtype=np.int64)
    try:
        pooled_split, audit = cal_group_splits(x, y, [{'cal': all_rows}], fraction, seed)
        holdout = pooled_split[0][1]
    except InfeasibleDesign:
        # With only one group, reserving it for threshold estimation retains
        # group isolation. Each client's zero-benign policy still applies.
        holdout = all_rows
        audit = {'global_exact_feature_overlap': 0, 'method': 'single CAL group reserved for holdout'}
    is_holdout = np.zeros(len(y), dtype=bool)
    is_holdout[holdout] = True
    splits, counts = [], []
    for client in roster:
        rows = client['cal']
        mask = is_holdout[rows]
        splits.append((np.flatnonzero(~mask), np.flatnonzero(mask)))
        counts.append({'fit_rows': int((~mask).sum()), 'holdout_rows': int(mask.sum()),
                       'holdout_benign_rows': int((y[rows[mask]] == 0).sum())})
    return splits, {'assignment': audit, 'method': 'pooled grouped CAL projected onto client rosters',
                    'global_exact_feature_overlap': 0, 'reason': reason, 'clients': counts}


def _model(raw, classes, device, seed):
    """Fit TRAIN coordinates and initialize the primary eight-member dual-head architecture."""
    core.seed(seed)
    transform = core.Transform().fit(raw, neural=True)
    net, bins = core.make_model(raw.shape[1], classes, 'ple_cross', x=transform(raw), feature_attention=True)
    net = make_binary_alarm_model(net, bins).to(device)
    setup_bytes = sum(a.nbytes for a in (transform.median, transform.mean, transform.scale))
    setup_bytes += sum(b.numel() * b.element_size() for b in bins)
    return net, transform, setup_bytes


def _fingerprint(net):
    digest = sha256()
    for name, tensor in (*net.named_parameters(), *net.named_buffers()):
        digest.update(name.encode())
        digest.update(str((list(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _snapshot(net):
    return deepcopy(net).cpu().eval()


def _identity(x):
    return x


def _fit_block(net, xy, prior, epochs, rng, args, client, block, family, history):
    """Use the same batches, dropout seed, loss and AdamW resets in every matched arm."""
    torch.manual_seed(args.seed + 10_003 * block + client)
    started = time.perf_counter()
    loss = _train_client(net, _identity, xy, (prior, None), epochs, rng, args, torch.device(args.device))
    if args.device == 'cuda':
        torch.cuda.synchronize()
    history.append(dict(
        family=family, client=client, block=block, epochs=epochs, train_rows=len(xy[1]),
        row_visits=epochs * len(xy[1]), steps=epochs * math.ceil(len(xy[1]) / args.batch_size),
        loss=loss, seconds=time.perf_counter() - started,
    ))
    print(f'{family} client {client + 1}/{args.clients}, block {block}, epochs {epochs}, loss {loss:.5f}', flush=True)


def _train(train, classes, args, *, fit_common_local=True, fit_private_local=True):
    device = torch.device(args.device)
    schedule = _epoch_schedule(args.base_epochs, args.rounds)
    counts = [len(y) for _, y in train]
    priors = [args.prior_strength * core.cached_train_log_prior(y, classes) for _, y in train]
    history, fitted = [], {}
    sample = _pooled_train_sample(train, PREPROCESS_ROWS, args.seed + 104_729)
    initial, common, setup_bytes = _model(sample, classes, device, args.seed)
    setup_sample_bytes = sample.nbytes
    del sample
    local_families = [family for family, enabled in (('local_private', fit_private_local),
                                                      ('local_common', fit_common_local)) if enabled]
    for family in local_families:
        fit5, fit7 = [], []
        for i, (raw, labels) in enumerate(train):
            if family == 'local_private':
                model, transform, _ = _model(raw, classes, device, args.seed)
            else:
                model, transform = deepcopy(initial), common
            xy = (transform(raw), labels)
            rng = np.random.default_rng(args.seed + 79)
            for block, epochs in enumerate(schedule, 1):
                _fit_block(model, xy, priors[i], epochs, rng, args, i, block, family, history)
            fit5.append((_snapshot(model), transform))
            _fit_block(model, xy, priors[i], FINETUNE_EPOCHS, rng, args, i, len(schedule) + 1, family, history)
            fit7.append((_snapshot(model), transform))
            del model, xy
        fitted[f'{family}_5'], fitted[f'{family}_7'] = fit5, fit7

    train_scaled = [(common(x), y) for x, y in train]
    rngs = [np.random.default_rng(args.seed + 79) for _ in train]
    current = deepcopy(initial)
    model = deepcopy(initial)
    weights = dict(model.named_parameters())
    model_bytes = sum(p.numel() * p.element_size() for p in weights.values())
    for block, epochs in enumerate(schedule, 1):
        average = {n: torch.zeros_like(p, device='cpu', dtype=torch.float64) for n, p in weights.items()}
        for i, xy in enumerate(train_scaled):
            model.load_state_dict(current.state_dict())
            _fit_block(model, xy, priors[i], epochs, rngs[i], args, i, block, 'fedavg', history)
            for name, param in weights.items():
                average[name].add_(param.detach().cpu(), alpha=counts[i] / sum(counts))
        with torch.no_grad():
            for name, param in current.named_parameters():
                if not torch.isfinite(average[name]).all():
                    raise FloatingPointError(f'Nonfinite global parameter: {name}')
                param.copy_(average[name])
    frozen_global = _snapshot(current)
    fitted[GLOBAL] = [(frozen_global, common)] * len(train)
    fitted[PERSONAL] = []
    for i, xy in enumerate(train_scaled):
        model.load_state_dict(current.state_dict())
        _fit_block(model, xy, priors[i], FINETUNE_EPOCHS, rngs[i], args, i, len(schedule) + 1,
                   'personalization', history)
        fitted[PERSONAL].append((_snapshot(model), common))
    communication = []
    for mode in (*fitted, INHERITED):
        pooled = not mode.startswith('local_private')
        federated = mode.startswith('fedavg')
        per_round = 2 * len(train) * model_bytes if federated else 0
        communication.append(dict(
            mode=mode, parameter_count=sum(p.numel() for p in weights.values()),
            model_bytes=model_bytes, communication_rounds=len(schedule) if federated else 0,
            logical_model_bytes_per_round=per_round, logical_model_bytes_schedule=per_round * len(schedule),
            final_global_delivery_bytes_if_sent_separately=len(train) * model_bytes if federated else 0,
            shared_transform_and_ple_distribution_bytes=len(train) * setup_bytes if pooled else 0,
            pooled_preprocessing_sample_feature_bytes=setup_sample_bytes if pooled else 0,
        ))
    return fitted, history, communication


def _calibrate(fitted, data, roster, split, args):
    cal_x, cal_y = data.parts['cal']
    cutoffs, hashes = {}, {}
    for mode, states in fitted.items():
        cutoffs[mode], hashes[mode] = [], []
        for i, (net, transform) in enumerate(states):
            rows = roster[i]['cal'][split[i][1]]
            p = _predict(net.to(args.device), transform, cal_x[rows], len(data.names), args.device, args.batch_size)
            _, receipt = core.empirical_alarm_threshold(
                p, cal_y[rows], target_far=args.target_far, floor=args.threshold_floor,
                min_benign_rows=0, insufficient_policy='disable',
            )
            cutoffs[mode].append(receipt)
            hashes[mode].append(_fingerprint(net.cpu()))
    cutoffs[INHERITED] = cutoffs[GLOBAL]
    hashes[INHERITED] = hashes[PERSONAL]
    return cutoffs, hashes


def _validate(fitted, cutoffs, data, roster, args, role='val'):
    features, labels = data.parts[role]
    summary, clients, classes, confusion = [], [], [], []
    for mode, states in fitted.items():
        policies = [mode, INHERITED] if mode == PERSONAL else [mode]
        predicted = {key: np.full(len(labels), -1, dtype=np.int64) for key in policies}
        alarm = np.full(len(labels), np.nan, dtype=np.float64)
        for i, (net, transform) in enumerate(states):
            rows = roster[i][role]
            p = _predict(net.to(args.device), transform, features[rows], len(data.names), args.device, args.batch_size)
            net.cpu()
            for key in policies:
                result = core.hierarchical_decisions(p, cutoffs[key][i]['threshold'])
                predicted[key][rows] = result['predicted']
                alarm[rows] = result['attack_score']
                metric, _, _ = score(labels[rows], result['predicted'], result['attack_score'], data.names)
                clients.append(dict(mode=key, client=i, threshold=cutoffs[key][i]['threshold'], **metric))
        for key in policies:
            metric, per_class, matrix = score(labels, predicted[key], alarm, data.names)
            summary.append(dict(mode=key, seed=args.seed, dataset=args.dataset, role=role, **metric))
            classes.extend(dict(mode=key, **row) for row in per_class)
            confusion.extend(dict(mode=key, true_class=actual, predicted_class=decision, count=n)
                             for actual, row in zip(data.names, matrix, strict=True)
                             for decision, n in zip(data.names, row, strict=True))
    return summary, clients, classes, confusion


def _contrasts(summary, classes, seed, attack_names):
    by_mode = {r['mode']: r for r in summary}
    per_class = {(r['mode'], r['class']): r for r in classes}
    pairs = (
        ('local_private_5', GLOBAL), ('local_common_5', GLOBAL),
        ('local_private_7', PERSONAL), ('local_common_7', PERSONAL),
        (GLOBAL, INHERITED), (GLOBAL, PERSONAL), (INHERITED, PERSONAL),
    )
    rows = []
    for first, second in pairs:
        row = dict(reference=first, candidate=second, seed=seed)
        for key in ('accuracy', 'weighted_f1', 'macro_f1', 'far', 'fnr'):
            a, b = by_mode[first][key], by_mode[second][key]
            row[f'{key}_delta_pp'] = None if a is None or b is None else 100 * (b - a)
        for name in attack_names:
            a, b = per_class[first, name]['recall'], per_class[second, name]['recall']
            row[f'{name.lower()}_recall_delta_pp'] = None if a is None or b is None else 100 * (b - a)
        rows.append(row)
    return rows


def run(project: Path, output: Path, device: str, seed: int = SEED, dataset: str = DATASET, include_test: bool = False):
    """Fit seven prespecified operating points once, lock CAL, then score requested roles."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Pilot B seed must be an integer between 0 and 2**32 - 1.')
    if dataset not in DATASET_PARAMETERS or type(include_test) is not bool:
        raise ValueError('A registered dataset and a boolean include_test flag are required.')
    project, output = Path(project).resolve(), Path(output).resolve()
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cuda', 'cpu') or device == 'cuda' and not torch.cuda.is_available():
        raise ValueError(f'Unavailable device: {device}')
    output.mkdir(parents=True, exist_ok=True)
    args = Namespace(**DATASET_PARAMETERS[dataset], device=device, dataset=dataset, seed=seed, detector_objective='prior_adjusted',
                     tabm_binary_head='binary')
    args.clients, args.alpha = CLIENTS, ALPHA
    with _output_lock(output, filename='.pilot_b.lock'):
        if any(p.name != '.pilot_b.lock' for p in output.iterdir()):
            raise ValueError('Pilot B requires a fresh output directory.')
        plan = dict(
            dataset=dataset, seed=seed, protocol='grouped', dataset_root=str(project / 'dataset'),
            clients=CLIENTS, alpha=ALPHA, sample_limit=None, scoring_role='val', test_scored=include_test,
            scored_roles=['val', 'test'] if include_test else ['val'],
            optimizer_blocks=_epoch_schedule(args.base_epochs, args.rounds), personalization_epochs=FINETUNE_EPOCHS,
            checkpoint='last step in every arm; no temporal weight averaging',
            head='primary eight-member dual head attention CrossPLE TabM', loss='prior_adjusted CE + alarm BCE',
            calibration='One local scalar from benign grouped CAL holdout for each frozen model. Additional '
                        'personalized operating point inherits the exact five FedAvg thresholds.',
            preprocessing='Private: all local TRAIN. Common and FedAvg: identical pooled TRAIN-only 65536-row '
                          'preprocessing sample; the common local control exchanges no weights but uses shared setup.',
            communication='Logical trainable tensor bytes. Each round has one download and one upload per client. '
                          'Final model delivery is itemized separately. Setup lists the sample size in feature bytes '
                          'and numeric bytes to broadcast coordinates; no measured transport or privacy guarantee.',
            checkpoint_role='No VAL-selected checkpoint; all contrasts are exploratory on previously examined data.',
            configuration=vars(args), torch_version=str(torch.__version__), source_sha256=_hash(Path(__file__)),
        )
        _write(output / 'plan.json', plan)
        print(f'Verifying {dataset} source files and rebuilding grouped roles...', flush=True)
        data = load_revision_data(dataset, project / 'dataset', split_protocol='grouped')
        parts = {k: data.parts[k] for k in ('train', 'cal', 'val')}
        allocation_parts = {**parts, 'test': data.parts['test']} if include_test else parts
        roster, repairs = allocate_clients(allocation_parts, len(data.names), CLIENTS, ALPHA, seed)
        test_clients = [r['test'] for r in roster] if include_test else []
        repairs.pop('test', None)
        for allocations in roster:
            allocations['test'] = np.empty(0, dtype=np.int64)
        splits, cal_audit = _split_cal(parts, roster, args.cal_fit_fraction, seed)
        train = [(parts['train'][0][r['train']], parts['train'][1][r['train']]) for r in roster]
        support = [dict(zip(data.names, np.bincount(y, minlength=len(data.names)).tolist())) for _, y in train]
        _write(output / 'data_audit.json', dict(
            source_hashes=data.audit['source_files_sha256'], roles={k: len(parts[k][1]) for k in parts},
            role_identity_hashes={k: data.audit['source_identity_sha256_by_role'][k] for k in parts},
            exact_overlap=data.audit['exact_feature_audit']['cross_role_exact_overlap'], roster_sha256=_roster_hash(roster),
            roster_repairs=repairs, ordered_class_names=data.names, train_class_support_by_client=support,
            cal_split=cal_audit,
        ))
        print(f'Pilot B: TRAIN rows by client {[len(y) for _, y in train]}; device={device}', flush=True)
        fitted, history, communication = _train(train, len(data.names), args)
        del train
        write_csv(output / 'training.csv', history)
        write_csv(output / 'communication.csv', communication)
        cutoffs, hashes = _calibrate(fitted, data, roster, splits, args)
        _write(output / 'cal_lock.json', dict(thresholds=cutoffs, frozen_tensors_sha256=hashes,
                                               cal_assignment_sha256=_hash(output / 'data_audit.json')))
        attack_names = ('Worms', 'Backdoor', 'Analysis') if dataset == DATASET else data.names[1:]
        summary, clients, classes, confusion = _validate(fitted, cutoffs, data, roster, args)
        for filename, rows in (
            ('summary.csv', summary), ('by_client.csv', clients), ('per_class.csv', classes),
            ('contrasts.csv', _contrasts(summary, classes, seed, attack_names)),
        ):
            write_csv(output / filename, rows)
        if include_test:
            write_csv(output / 'confusion.csv', confusion)
            for client, rows in zip(roster, test_clients, strict=True):
                client['test'] = rows
            test_labels = data.parts['test'][1]
            _write(output / 'test_audit.json', dict(
                rows=len(test_labels), client_rows=[len(r) for r in test_clients],
                ordered_class_support=dict(zip(data.names, np.bincount(test_labels, minlength=len(data.names)).tolist())),
                source_identity_sha256=data.audit['source_identity_sha256_by_role']['test'],
                roster_sha256=_roster_hash(roster), cal_lock_sha256=_hash(output / 'cal_lock.json'),
                routing='Seeded permutation split among clients in equal counts, without using TEST labels.',
            ))
            test_summary, clients, classes, confusion = _validate(fitted, cutoffs, data, roster, args, 'test')
            for filename, rows in (('summary_test.csv', test_summary), ('by_client_test.csv', clients),
                                   ('per_class_test.csv', classes), ('confusion_test.csv', confusion),
                                   ('contrasts_test.csv', _contrasts(test_summary, classes, seed, attack_names))):
                write_csv(output / filename, rows)
        receipt = dict(status='complete', cases=1, seed=seed, dataset=dataset, scored_role='val',
                       scored_roles=plan['scored_roles'], test_scored=include_test, modes=[r['mode'] for r in summary],
                       artifacts=_bindings(output, FILES + TEST_FILES if include_test else FILES))
        _write(output / 'complete.json', receipt)
        return receipt
