"""Sample resident-model timing inputs by position in the original grouped TEST route."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np


DATASETS = ('CIC-IoV-2024', 'CIC-IDS-2017', 'CIC-UNSW-NB15', 'Car-Hacking')
EVAL_ROWS = 256
WARM_ROWS = 32
SEED = 42


def digest(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from src.forest_data import load_main_data
    for name in args.datasets:
        print(f'Rebuilding {name} grouped TEST and seed {SEED} receiver allocation', flush=True)
        case = args.run / 'grouped' / name / f'seed{SEED}'
        archived = json.loads((case / 'data_audit.json').read_text(encoding='utf-8'))
        fresh = load_main_data(args.project, name, SEED, clients=3, alpha=0.8)
        for key in ('source_identity_sha256_by_role', 'source_files_sha256', 'role_rows',
                    'ordered_features', 'ordered_classes'):
            if fresh.audit[key] != archived[key]:
                raise ValueError(f'{name}: {key} differs from main experiment')
        view = archived['routing']['test']['uniform']
        if fresh.audit['routing']['test']['uniform'] != view or view['uses_evaluation_labels']:
            raise ValueError(f'{name}: uniform TEST route mismatch')
        test_x, test_y = fresh.evaluation['test']
        archive = {}
        manifest = dict(dataset=name, model_seed=SEED, rows_per_receiver=EVAL_ROWS,
                        warm_rows_per_receiver=WARM_ROWS, ordered_features=fresh.features,
                        ordered_classes=fresh.names, test_rows=len(test_x),
                        test_source_identity_sha256=archived['source_identity_sha256_by_role']['test'],
                        seed_sequence='(42, 8675309, dataset_index, receiver); default_rng choice without replacement',
                        dataset_order=list(DATASETS), receivers=[])
        for i, roster in enumerate(fresh.routes['test']['uniform']):
            stream = np.random.default_rng(np.random.SeedSequence([SEED, 8675309, DATASETS.index(name), i]))
            positions = stream.choice(roster, size=EVAL_ROWS + WARM_ROWS, replace=False)
            timed, warm = positions[:EVAL_ROWS], positions[EVAL_ROWS:]
            archive.update({f'x{i}': test_x[timed], f'idx{i}': timed, f'y{i}': test_y[timed],
                            f'warm{i}': test_x[warm], f'warm_idx{i}': warm})
            manifest['receivers'].append(dict(receiver=i, route_rows=len(roster),
                route_positions_sha256=digest(roster, '<i8'), measured_indices_sha256=digest(timed, '<i8'),
                measured_features_sha256=digest(test_x[timed], '<f4'),
                warm_indices_sha256=digest(warm, '<i8'), warm_features_sha256=digest(test_x[warm], '<f4'),
                measured_true_class_counts=np.bincount(test_y[timed], minlength=len(fresh.names)).tolist()))
        np.savez_compressed(args.out / f'{name}.npz', **archive)
        (args.out / f'{name}.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'Wrote and verified {name}: {3 * EVAL_ROWS} measured and {3 * WARM_ROWS} warm rows', flush=True)
        del fresh, archive, test_x, test_y
        gc.collect()


if __name__ == '__main__':
    main()
