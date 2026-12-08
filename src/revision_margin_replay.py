"""Measure attack subtype score margins on the verified primary validation replay."""

import argparse
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import revision_reserved_test as reserved
from .experiment_config import DATASETS, ROOT
from .revision_cal_diagnostics import fit_saturation, observed_round_rows
from .revision_report import write_csv
from .revision_run import SEEDS, _parser, _run_case, _source_hashes, grouped_validation_arguments
from .revision_score_margin import validation_margin_rows
from .revision_v12 import _bindings, _hash, _output_lock, _read, _write


class _MarginReplay(reserved._Replay):
    def capture_development(self, roster, clients, predictions, scores):
        super().capture_development(roster, clients, predictions, scores)
        self.saturation = [fit_saturation(client) for client in clients]


def _measure_case(data, dataset, seed, args, expected, working_dir):
    """Verify the fitted model and original decisions before inspecting any margins."""
    replay = _MarginReplay()
    with TemporaryDirectory(dir=working_dir) as temporary:
        case = _run_case(data, dataset, 'grouped', 'main', seed, 3, 0.8, args,
                         Path(temporary), portable_replay=replay)
        actual = reserved._reference_case(case)
        reserved._verify_replay(expected, actual)
        replay.verify_frozen_rules(actual['thresholds'])
        rows, fit_rows = [], []
        labels = data.parts['val'][1]
        for i, (client, probabilities) in enumerate(zip(replay.roster, replay.val_probabilities, strict=True)):
            predictions = {mode: replay.val_labels[mode][i] for mode in reserved.MODES}
            rows.extend(validation_margin_rows(
                probabilities, labels[client['val']], predictions,
                replay.vectors['local_only', i], replay.vectors['full', i],
                dataset=dataset, seed=seed, client=i,
            ))
            for row in replay.saturation[i]:
                fit_rows.append({'dataset': dataset, 'seed': seed, 'client': i, 'role': 'cal_fit', **row})
        round_rows = observed_round_rows(case, _read(Path(temporary) / 'adapter_diagnostics_private.json'))
        all_rows = [row for row in fit_rows if row['population'] == 'all']
        if any(row['cal_fit_rows'] != sum(r['rows'] for r in all_rows)
               or row['saturated_rows_all_classes'] != sum(r['saturated_rows'] for r in all_rows)
               for row in round_rows):
            raise ValueError('CAL-fit confidence counts differ from the recorded primary round diagnostics')
    return {'score_margins': rows, 'cal_fit_saturation': fit_rows, 'adapter_round_diagnostics': round_rows}


def export_archived_rounds(archive, output, datasets=DATASETS):
    """Extract existing primary round diagnostics and bind their local source files."""
    stage, output = Path(archive).resolve(), Path(output).resolve()
    if (stage / 'alarm_comparison').is_dir():
        stage = stage / 'alarm_comparison'
    if output.is_relative_to(Path(archive).resolve()) or stage.is_relative_to(output):
        raise ValueError('Choose a separate output directory for the archived diagnostics')
    reference = _read(reserved.REFERENCE)
    datasets = list(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        raise ValueError('Choose distinct registered datasets')
    extracted = reserved.build_reference(stage, datasets, SEEDS)
    if (reference['archive_receipt_sha256'] != extracted['archive_receipt_sha256']
            or any(reference['datasets'][d] != extracted['datasets'][d] for d in datasets)):
        raise ValueError('Archived stage differs from the published primary validation reference')
    rows, files = [], []
    for dataset in datasets:
        for seed in SEEDS:
            prefix = f'experiment/{dataset}/grouped/main/seed_{seed}/'
            result, private = prefix + 'result.json', prefix + 'adapter_diagnostics_private.json'
            rows.extend(observed_round_rows(_read(stage / result), _read(stage / private)))
            files.extend((result, private))
    output.mkdir(parents=True, exist_ok=True)
    with _output_lock(output, filename='.margin_lock'):
        receipt = output / 'archived_rounds_complete.json'
        name = 'adapter_round_diagnostics.csv'
        provenance = {'status': 'completed', 'cases': len(datasets) * len(SEEDS), 'rounds': len(rows),
                      'source_stage': str(stage), 'stage_receipt_sha256': extracted['archive_receipt_sha256'],
                      'source_files_sha256': _bindings(stage, files),
                      'source_scope': 'Published result hashes verified. Local private round logs matched to '
                                      'their public receipts and fingerprinted at extraction.'}
        if receipt.exists():
            if _read(receipt) != {**provenance, 'artifacts': _bindings(output, [name])}:
                raise ValueError('Archived round diagnostics or their sources changed')
            return _read(receipt)
        if set(p.name for p in output.iterdir()) - {'.margin_lock', name}:
            raise ValueError('Use an empty directory for the archived round diagnostics')
        write_csv(output / name, rows)
        provenance['artifacts'] = _bindings(output, [name])
        _write(receipt, provenance)
        return provenance


def run_margin_replay(output, *, data_root=ROOT / 'dataset', device='auto', datasets=DATASETS):
    """Save aggregate VAL statistics for each seed and resume verified cases in place."""
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    datasets = list(datasets)
    if not datasets or len(datasets) != len(set(datasets)) or set(datasets) - set(DATASETS):
        raise ValueError('Choose distinct registered datasets')
    if output.is_relative_to(data_root) or data_root.is_relative_to(output):
        raise ValueError('Use separate data and output directories')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError(f'Unavailable device: {device}')

    reference = reserved._read(reserved.REFERENCE)
    source_dir = Path(__file__).parent
    plan = {
        'schema': 2, 'scope': 'grouped CAL fit and VAL only, verified against archived primary benchmark',
        'datasets': datasets, 'seeds': list(SEEDS), 'device': device, 'data_root': str(data_root),
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'reference_sha256': reserved._digest(reference),
        'source_sha256': {**_source_hashes(), **_bindings(source_dir, (
            'revision_reserved_test.py', 'revision_score_margin.py', 'revision_margin_replay.py', 'revision_cal_diagnostics.py',
        ))},
    }
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'margin_plan.json'
    if not plan_path.exists() and any(p.name != '.margin_lock' for p in output.iterdir()):
        raise ValueError('Choose an empty directory or an existing score margin run')
    arguments = grouped_validation_arguments(output, data_root, device, datasets, SEEDS)
    args = _parser().parse_args([*arguments, '--portable-detector', 'binary_swa',
                                '--threshold-insufficient-policy', 'disable'])
    with _output_lock(output, filename='.margin_lock'):
        if plan_path.exists() and _read(plan_path) != plan:
            raise ValueError('Margin run configuration or source changed; use a fresh output directory')
        if not plan_path.exists():
            _write(plan_path, plan)
        complete = output / 'margin_complete.json'
        if complete.exists():
            saved = _read(complete)
            if saved['artifacts'] != _bindings(output, saved['artifacts']):
                raise ValueError('Completed margin artifacts changed')
            return saved
        tables = {'score_margins': [], 'cal_fit_saturation': [], 'adapter_round_diagnostics': []}
        files = ['margin_plan.json']
        for dataset in datasets:
            archived = reference['datasets'][dataset]
            data = reserved.load_revision_data(dataset, data_root, split_protocol='grouped')
            if reserved._digest(data.audit) != archived['audit_sha256']:
                raise ValueError(f'{dataset} data or grouped split differs from the manuscript reference')
            for seed in SEEDS:
                folder = output / dataset / f'seed_{seed}'
                folder.mkdir(parents=True, exist_ok=True)
                case_path, binding = folder / 'margin_rows.json', folder / 'margin_receipt.json'
                expected = archived['cases'][str(seed)]
                case_id = {'dataset': dataset, 'seed': seed, 'reference_sha256': reserved._digest(expected)}
                if binding.exists():
                    if _read(binding) != {**case_id, 'rows_sha256': _hash(case_path)}:
                        raise ValueError(f'Invalid margin receipt in {folder}')
                else:
                    print(f'{dataset} | seed {seed} | replaying grouped VAL for score margins', flush=True)
                    _write(case_path, _measure_case(data, dataset, seed, args, expected, folder))
                    _write(binding, {**case_id, 'rows_sha256': _hash(case_path)})
                measured = _read(case_path)
                if set(measured) != set(tables):
                    raise ValueError(f'Missing mechanism diagnostics in {folder}')
                for name, table in tables.items():
                    table.extend(measured[name])
                files.extend(str(path.relative_to(output).as_posix()) for path in (case_path, binding))
            del data
        for name, table in tables.items():
            files.append(name + '.csv')
            write_csv(output / files[-1], table)
        receipt = {'status': 'completed', 'roles': ['cal_fit', 'val'], 'cases': len(datasets) * len(SEEDS),
                   'artifacts': _bindings(output, files)}
        _write(complete, receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--out', type=Path, required=True, help='New or matching VAL margin output directory')
    parser.add_argument('--dataset', choices=DATASETS, nargs='+', default=DATASETS)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--archive-rounds', type=Path, help='Export existing primary round measurements without refitting')
    args = parser.parse_args(argv)
    if args.archive_rounds:
        result = export_archived_rounds(args.archive_rounds, args.out, args.dataset)
        print(f"Verified {result['rounds']} archived rounds. See {args.out.resolve() / 'adapter_round_diagnostics.csv'}")
        return 0
    result = run_margin_replay(args.out, data_root=args.data_root, device=args.device, datasets=args.dataset)
    print(f"Verified {result['cases']} VAL cases. See {args.out.resolve() / 'score_margins.csv'}", flush=True)
    return 0
