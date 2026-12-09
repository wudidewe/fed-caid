"""Verify persisted timing inputs against their manifests and report class support."""

from pathlib import Path
import argparse
import json

import numpy as np

from .prepare_inputs import DATASETS, digest


def check_inputs(root):
    for dataset in DATASETS:
        manifest = root / f'{dataset}.json'
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
        published = Path(__file__).parent / 'manifests' / manifest.name
        if metadata != json.loads(published.read_text(encoding='utf-8')):
            raise ValueError(f'{dataset}: sampled TEST positions differ from the published manifest')
        with np.load(manifest.with_suffix('.npz'), allow_pickle=False) as contents:
            all_positions = []
            total_support = np.zeros(len(metadata['ordered_classes']), dtype=np.int64)
            for r in metadata['receivers']:
                i = r['receiver']
                x, pos = contents[f'x{i}'], contents[f'idx{i}']
                wx, wpos = contents[f'warm{i}'], contents[f'warm_idx{i}']
                if x.shape != (256, len(metadata['ordered_features'])) or wx.shape != (32, x.shape[1]):
                    raise ValueError(f'{dataset}: incorrect timing sample shape for receiver {i}')
                for array, dtype, field in ((x, '<f4', 'measured_features_sha256'), (wx, '<f4', 'warm_features_sha256'),
                                            (pos, '<i8', 'measured_indices_sha256'), (wpos, '<i8', 'warm_indices_sha256')):
                    if digest(array, dtype) != r[field]:
                        raise ValueError(f'{dataset}: sample differs for receiver {i} ({field})')
                support = np.bincount(contents[f'y{i}'], minlength=len(total_support))
                if support.tolist() != r['measured_true_class_counts']:
                    raise ValueError(f'{dataset}: timing class counts differ for receiver {i}')
                total_support += support
                all_positions.extend([pos,wpos])
            indices = np.concatenate(all_positions)
            if len(np.unique(indices)) != 864 or indices.min() < 0 or indices.max() >= metadata['test_rows']:
                raise ValueError(f'{dataset}: timing sample includes repeated or invalid TEST positions')
            print(metadata['dataset'], 'measured=768; warm=96; distinct indices=864;', 'benign/attack labels:', total_support[0], sum(total_support[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check_inputs(parser.parse_args().root)
