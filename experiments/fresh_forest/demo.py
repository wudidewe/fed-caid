"""Train and score the forest benchmark on a small synthetic dataset using CPU."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from src.forest_data import ForestMainData
from .report import summarize
from .run import run_case


def synthetic_data(seed):
    rng = np.random.default_rng(seed)

    def draw(labels):
        labels = np.asarray(labels, dtype=np.int64)
        x = rng.normal(size=(len(labels), 4)).astype('float32')
        x[:, 0] += (labels > 0) * 3
        x[:, 1] += labels * 2
        return x, labels

    names = ['benign', 'subtype A', 'subtype B']
    train = [draw(rng.choice(3, size=144, p=prior)) for prior in
             ((.5, .4, .1), (.5, .25, .25), (.5, .1, .4))]
    cal = [draw(np.zeros(128, dtype=int)) for _ in train]
    evaluation, routes = {}, {}
    for role in ('val', 'test'):
        x, y = draw(rng.permutation(np.tile([0, 0, 1, 2], 30)))
        evaluation[role] = x, y
        routes[role] = {'uniform': np.array_split(rng.permutation(len(y)), len(train)),
                        'label_skew': np.array_split(np.argsort(y, kind='stable'), len(train))}
    return ForestMainData(names, ['x0', 'x1', 'x2', 'x3'], train, cal, evaluation, routes,
                          {'synthetic': True, 'seed': seed})


def run_demo(output=None):
    if output is None:
        parent = Path.cwd() / 'outputs' / 'fedcaid_demo'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix='run_', dir=parent))
    else:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    print(f'Synthetic CPU example | {output.resolve()}', flush=True)
    run_case(output, 'Synthetic', 42, 'synthetic', 'cpu', data=synthetic_data(42))
    report = summarize(output)
    from .publication_figures import draw_demo
    draw_demo(report, output / 'figures')
    print(f'Synthetic report | {report / "SUMMARY.md"}', flush=True)
    print(f'Synthetic figure | {output / "figures"}', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New output directory')
    run_demo(parser.parse_args().out)
