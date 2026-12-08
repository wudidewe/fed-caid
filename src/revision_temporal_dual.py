"""Evaluate the primary dual head TabM and scalar CAL rule on the later NB15 day."""

import argparse
import platform
from dataclasses import replace
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .experiment_config import ROOT
from .revision_report import write_csv
from .revision_reserved_test import MODES, ROLES, _digest, _measure, _ordered_rows, _Replay, _tables, _test_rows
from .revision_run import SEEDS, _parser, _roster_hash, _run_case, _source_hashes, allocate_clients
from .revision_temporal import DATASET, load_temporal_data
from .revision_temporal_reference import (
    REFERENCE,
    compare_reference,
    reference_summary,
    verify_reference_audit,
    verify_reference_roster,
)
from .revision_v12 import _bindings, _hash, _output_lock, _read, _write

PROTOCOL = 'temporal_purged'
CASE_FILES = (
    'temporal_lock.json',
    'temporal_result.json',
    'private_DO_NOT_UPLOAD/val_decisions.npz',
    'private_DO_NOT_UPLOAD/test_decisions.npz',
)
TABLES = (
    'metrics_by_seed.csv',
    'per_class.csv',
    'decision_changes.csv',
    'metrics_summary.csv',
    'paired_intervals.csv',
    'temporal_reference_by_seed.csv',
    'temporal_reference_summary.csv',
)


def _write_or_verify(path, record):
    if path.exists():
        if _digest(_read(path)) != _digest(record):
            raise ValueError(f'{path.name} differs from its recorded value. Use a new output directory.')
    else:
        _write(path, record)


def _state_hashes(replay):
    """Bind all fitted parameters, inference buffers, TRAIN transforms and adapter vectors."""
    records = []
    for i, detector in enumerate(replay.detectors):
        digest = sha256()
        for name, tensor in chain(detector.model.named_parameters(), detector.model.named_buffers()):
            values = tensor.detach().cpu().contiguous().numpy()
            digest.update(_digest([name, str(values.dtype), values.shape]).encode('ascii'))
            digest.update(values.tobytes())
        records.append(
            {
                'client': i,
                'detector_sha256': digest.hexdigest(),
                'transform_sha256': _digest(detector.transform.state()),
                'adapter_sha256': {
                    mode: sha256(np.ascontiguousarray(replay.vectors[mode, i], dtype='<f8')).hexdigest()
                    for mode in ('local_only', 'full')
                },
            }
        )
    return records


def _case(root, data, cli, seed, plan_sha256, audit_sha256):
    root.mkdir(parents=True, exist_ok=True)
    test_x, test_y = data.parts['test']
    # Empty owned arrays prevent access to held out rows even through a NumPy view's base.
    development = replace(
        data,
        parts={
            **data.parts,
            'test': (np.empty((0, test_x.shape[1]), dtype=test_x.dtype), np.empty(0, dtype=test_y.dtype)),
        },
        audit={},
        test_unseen_mask=np.zeros(0, dtype=bool),
    )
    replay = _Replay()
    with TemporaryDirectory(prefix='fitting_', dir=root) as scratch:
        fitted = _run_case(
            development, DATASET, PROTOCOL, 'main', seed, 3, 0.8, cli, Path(scratch), portable_replay=replay
        )
    settings = fitted['settings']
    if (
        fitted['seed'] != seed
        or fitted['dataset'] != DATASET
        or fitted['protocol'] != PROTOCOL
        or settings.get('test_evaluated') is not False
        or settings.get('train_sampling') != 'all_rows'
        or settings.get('portable_detector') != 'binary_swa'
        or settings.get('cal_split_protocol') != 'exact_feature_group'
    ):
        raise ValueError('Unexpected detector, training data, or CAL split in the development case')
    calibration = sorted((r for r in fitted['calibration'] if r['mode'] == MODES[0]), key=lambda r: r['client'])
    if [r['client'] for r in calibration] != [0, 1, 2]:
        raise ValueError('A scalar CAL threshold is required for each client')
    cutoffs = [r['threshold'] for r in calibration]
    replay.verify_frozen_rules(cutoffs)
    roster, _ = allocate_clients(data.parts, len(data.names), 3, 0.8, seed)
    partition = _roster_hash(roster)
    verify_reference_roster(seed, partition)
    development_hash = _roster_hash([{**c, 'test': np.empty(0, dtype=np.int64)} for c in roster])
    if development_hash != fitted['partition_sha256'] or development_hash != _roster_hash(replay.roster):
        raise ValueError('Opening the later day changed the development client allocation')

    val = _ordered_rows('val', data.parts['val'][1], roster)
    for i, client in enumerate(roster):
        rows = client['val']
        val['alarm_probability'][rows] = replay.val_scores[i]
        for mode in MODES:
            val[mode][rows] = replay.val_labels[mode][i]
    evaluations, changes = _measure('val', val, slice(None), data.names)
    reference_val = {r['mode']: r for r in fitted['evaluations'] if r['role'] == 'val'}
    for row in evaluations:
        reference_row = reference_val[row['mode']]
        if any(_digest(row[key]) != _digest(reference_row[key]) for key in ('matrix', 'metrics', 'per_class')):
            raise ValueError('Temporal development metrics differ from the frozen VAL replay')

    unique = data.test_unseen_mask
    if unique.dtype != np.bool_ or unique.shape != (len(test_y),):
        raise ValueError('Expected a boolean selection aligned to the later TEST day')
    state = _state_hashes(replay)
    lock = {
        'dataset': DATASET,
        'protocol': PROTOCOL,
        'seed': seed,
        'plan_sha256': plan_sha256,
        'data_audit_sha256': audit_sha256,
        'partition_sha256': partition,
        'development_partition_sha256': development_hash,
        'cal_split_sha256': settings['cal_split_audit']['assignment_sha256'],
        'settings': settings,
        'thresholds': cutoffs,
        'scalar_calibration': calibration,
        'fitted_clients': state,
        'val_gate': 'temporal development decisions replayed before later day inference',
        'val_metrics_sha256': _digest(evaluations),
        'threshold_source': 'earlier CAL holdout',
        'test_unique_unseen_index_sha256': sha256(
            np.ascontiguousarray(np.flatnonzero(unique), dtype='<u8')
        ).hexdigest(),
        'test_open_for_model_selection': False,
    }
    lock_path = root / 'temporal_lock.json'
    _write_or_verify(lock_path, lock)
    lock_hash = _hash(lock_path)
    test = _test_rows(data, roster, replay, cutoffs, settings['batch_size'])
    if _hash(lock_path) != lock_hash or _state_hashes(replay) != state:
        raise ValueError('The frozen inference state changed while scoring the later TEST day')
    for role, view in (('test', slice(None)), ('test_unique_unseen', unique)):
        measured, flipped = _measure(role, test, view, data.names)
        evaluations.extend(measured)
        changes.extend(flipped)
    private = root / 'private_DO_NOT_UPLOAD'
    private.mkdir(exist_ok=True)
    np.savez_compressed(private / 'val_decisions.npz', **val)
    np.savez_compressed(private / 'test_decisions.npz', **test, unique_unseen=unique)
    result = {
        'dataset': DATASET,
        'seed': seed,
        'protocol': PROTOCOL,
        'partition_sha256': partition,
        'temporal_lock_sha256': lock_hash,
        'evaluations': evaluations,
        'paired_decision_changes': changes,
    }
    _write(root / 'temporal_result.json', result)
    _write(
        root / 'case.complete.json',
        {
            'status': 'completed',
            'dataset': DATASET,
            'seed': seed,
            'plan_sha256': plan_sha256,
            'data_audit_sha256': audit_sha256,
            'artifacts': _bindings(root, CASE_FILES),
        },
    )
    return result


def _load_case(folder, seed, plan_sha256, audit_sha256):
    receipt = _read(folder / 'case.complete.json')
    if (
        receipt.get('status'),
        receipt.get('dataset'),
        receipt.get('seed'),
        receipt.get('plan_sha256'),
        receipt.get('data_audit_sha256'),
    ) != ('completed', DATASET, seed, plan_sha256, audit_sha256):
        raise ValueError(f'Invalid temporal case receipt for seed {seed}')
    if receipt.get('artifacts') != _bindings(folder, CASE_FILES):
        raise ValueError(f'A saved temporal case artifact changed for seed {seed}')
    lock = _read(folder / 'temporal_lock.json')
    case = _read(folder / 'temporal_result.json')
    if (
        case.get('seed') != seed
        or case.get('dataset') != DATASET
        or case.get('protocol') != PROTOCOL
        or case.get('partition_sha256') != lock['partition_sha256']
        or case.get('temporal_lock_sha256') != receipt['artifacts']['temporal_lock.json']
        or lock.get('plan_sha256') != plan_sha256
        or lock.get('data_audit_sha256') != audit_sha256
        or lock.get('seed') != seed
    ):
        raise ValueError(f'Inconsistent temporal case result for seed {seed}')
    verify_reference_roster(seed, case['partition_sha256'])
    return case


def _verified_seed(folder, data, cli, seed, plan_sha256, audit_sha256):
    """Publish a seed directory only after its complete receipt and payloads agree."""
    if folder.exists():
        if not (folder / 'case.complete.json').is_file():
            raise ValueError(f'Missing completion receipt in the published seed directory {folder}')
        return _load_case(folder, seed, plan_sha256, audit_sha256)
    with TemporaryDirectory(prefix=f'.{folder.name}_attempt_', dir=folder.parent) as attempt:
        staged = Path(attempt) / folder.name
        _case(staged, data, cli, seed, plan_sha256, audit_sha256)
        result = _load_case(staged, seed, plan_sha256, audit_sha256)
        if folder.exists():
            raise FileExistsError(f'Seed directory appeared before publication: {folder}')
        staged.rename(folder)
    return result


def run_temporal_dual(output, project=ROOT, *, data_root=None, device='auto'):
    """Run or resume all five seeds for the primary detector on the original purged temporal roles."""
    root = Path(output).resolve()
    sources = Path(data_root).resolve() if data_root else Path(project).resolve() / 'dataset'
    if sources.is_relative_to(root) or root.is_relative_to(sources):
        raise ValueError('Output and input data must be separate')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError(f'Unavailable inference device: {device}')
    cli = _parser().parse_args(
        [
            '--dataset',
            DATASET,
            '--seeds',
            *map(str, SEEDS),
            '--device',
            device,
            '--out',
            str(root),
            '--data-root',
            str(sources),
            '--group-cal',
            '--development-only',
            '--no-tcp',
            '--no-figures',
            '--portable-detector',
            'binary_swa',
            '--threshold-insufficient-policy',
            'disable',
        ]
    )
    cli.protocol = PROTOCOL
    cli.scenarios = 'main'
    src = Path(__file__).parent
    plan = {
        'schema': 1,
        'dataset': DATASET,
        'protocol': PROTOCOL,
        'seeds': list(SEEDS),
        'device': device,
        'data_root': str(sources),
        'clients': 3,
        'alpha': 0.8,
        'detector': 'binary_swa',
        'alarm_rule': 'local_scalar_cal',
        'modes': list(MODES),
        'roles': list(ROLES),
        'scope': 'retrospective later day within the same benchmark capture collection',
        'earlier_role_exact_input_purge': True,
        'external_capture': False,
        'test_used_for_selection': False,
        'python': platform.python_version(),
        'torch': str(torch.__version__),
        'numpy': str(np.__version__),
        'historical_single_output_reference_sha256': _hash(REFERENCE),
        'source_sha256': {
            **_source_hashes(supplement=True),
            **_bindings(
                src,
                [
                    'revision_temporal_dual.py',
                    'revision_temporal_reference.py',
                    'revision_reserved_test.py',
                    'revision_v12.py',
                ],
            ),
        },
    }
    expected = ['plan.json', 'data_audit.json', *TABLES]
    for seed in SEEDS:
        expected.extend(f'seed_{seed}/{name}' for name in (*CASE_FILES, 'case.complete.json'))

    root.mkdir(parents=True, exist_ok=True)
    with _output_lock(root, filename='.temporal_dual_lock'):
        plan_path = root / 'plan.json'
        if not plan_path.exists() and any(p.name != '.temporal_dual_lock' for p in root.iterdir()):
            raise ValueError('Use an empty directory for a new temporal run')
        _write_or_verify(plan_path, plan)
        plan_hash = _hash(plan_path)
        audit_path = root / 'data_audit.json'
        complete = root / 'complete.json'
        if complete.exists():
            final = _read(complete)
            if (
                final.get('status') != 'completed'
                or final.get('cases') != len(SEEDS)
                or final.get('artifacts') != _bindings(root, expected)
            ):
                raise ValueError('Invalid final temporal receipt or changed artifacts')
            verify_reference_audit(_read(audit_path))
            for seed in SEEDS:
                _load_case(root / f'seed_{seed}', seed, plan_hash, final['artifacts']['data_audit.json'])
            return final
        data = load_temporal_data(sources, purge_exact=True)
        verify_reference_audit(data.audit)
        _write_or_verify(audit_path, data.audit)
        audit_hash = _hash(audit_path)
        cases = []
        for seed in SEEDS:
            folder = root / f'seed_{seed}'
            saved = folder / 'case.complete.json'
            print(
                f'{DATASET} | temporal dual head | seed {seed} | {"verify" if saved.exists() else "fit and score"}',
                flush=True,
            )
            cases.append(_verified_seed(folder, data, cli, seed, plan_hash, audit_hash))
        compared = compare_reference(cases)
        _tables(root, cases)
        write_csv(root / 'temporal_reference_by_seed.csv', compared)
        write_csv(root / 'temporal_reference_summary.csv', reference_summary(compared))
        receipt = {
            'status': 'completed',
            'scope': plan['scope'],
            'cases': len(cases),
            'artifacts': _bindings(root, expected),
        }
        _write(complete, receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        '--out',
        type=Path,
        default=ROOT / 'outputs' / 'nb15_dual_temporal',
        help='New or matching previous temporal output directory',
    )
    parser.add_argument('--data-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args(argv)
    output = args.out
    print(f'Temporal dual head output: {output.resolve()}', flush=True)
    result = run_temporal_dual(output, data_root=args.data_root, device=args.device)
    print(f'Completed {result["cases"]} temporal cases.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
