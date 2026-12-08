"""Train personalized dual head detectors and their matched local controls."""

from copy import deepcopy
import math
import time

import numpy as np
import torch

from . import utils as core
from .fedavg import _epoch_schedule, _pooled_train_sample, _train_client
from .calibration_split import InfeasibleDesign, cal_group_splits
from .alarm_model import make_binary_alarm_model
from .experiment_config import ALPHA, CLIENTS

PREPROCESS_ROWS = 65_536
FINETUNE_EPOCHS = 2
GLOBAL = 'fedavg_5'
PERSONAL = 'fedavg_personal_7'
INHERITED = 'fedavg_personal_7_inherited_cal'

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


def _snapshot(net):
    return deepcopy(net).cpu().eval()


def _identity(x):
    return x


def _fit_block(net, xy, prior, epochs, rng, args, client, block, family, history):
    """Use the same batches, dropout seed, loss and AdamW resets in every matched arm."""
    torch.manual_seed(args.seed + 10_003 * block + client)
    started = time.perf_counter()
    loss = _train_client(net, _identity, xy, prior, epochs, rng, args, torch.device(args.device))
    if args.device == 'cuda':
        torch.cuda.synchronize()
    history.append(dict(
        family=family, client=client, block=block, epochs=epochs, train_rows=len(xy[1]),
        row_visits=epochs * len(xy[1]), steps=epochs * math.ceil(len(xy[1]) / args.batch_size),
        loss=loss, seconds=time.perf_counter() - started,
    ))
    print(f'{family} client {client + 1}/{args.clients}, block {block}, epochs {epochs}, loss {loss:.5f}', flush=True)


def _train(train, classes, args):
    device = torch.device(args.device)
    schedule = _epoch_schedule(args.base_epochs, args.rounds)
    counts = [len(y) for _, y in train]
    priors = [args.prior_strength * core.cached_train_log_prior(y, classes) for _, y in train]
    history, fitted = [], {}
    sample = _pooled_train_sample(train, PREPROCESS_ROWS, args.seed + 104_729)
    initial, common, setup_bytes = _model(sample, classes, device, args.seed)
    setup_sample_bytes = sample.nbytes
    del sample
    # The private control has its own TRAIN preprocessing, weights and update stream.
    fit5, fit7 = [], []
    for i, (raw, labels) in enumerate(train):
        model, transform, _ = _model(raw, classes, device, args.seed)
        xy = (transform(raw), labels)
        rng = np.random.default_rng(args.seed + 79)
        for block, epochs in enumerate(schedule, 1):
            _fit_block(model, xy, priors[i], epochs, rng, args, i, block, 'local_private', history)
        fit5.append((_snapshot(model), transform))
        _fit_block(model, xy, priors[i], FINETUNE_EPOCHS, rng, args, i, len(schedule) + 1, 'local_private', history)
        fit7.append((_snapshot(model), transform))
        del model, xy
    fitted['local_private_5'], fitted['local_private_7'] = fit5, fit7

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
