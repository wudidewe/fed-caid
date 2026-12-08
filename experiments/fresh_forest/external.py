"""Fit independent client CatBoost classifiers and score both TEST routings."""

from pathlib import Path
from time import perf_counter

import catboost
import numpy as np

from src.result_io import write_json


def _numeric(x):
    # CatBoost handles missing values natively. Treat both infinities as missing.
    mask = np.isinf(x)
    return np.where(mask, np.nan, x) if mask.any() else x


def fit_predict_external(data, seed, device, case):
    out = Path(case) / 'local_catboost'
    out.mkdir(parents=True, exist_ok=True)
    x_test, _ = data.evaluation['test']
    routings = data.routes['test']
    predictions = {route: np.empty(len(x_test), dtype=np.int32) for route in routings}
    options = dict(iterations=200, depth=6, learning_rate=0.12, border_count=64,
                   loss_function='MultiClass', random_seed=seed, task_type='GPU' if device == 'cuda' else 'CPU',
                   thread_count=3, verbose=False, allow_writing_files=False)
    if device == 'cuda':
        options['devices'] = '0'
    timings = []
    for i, (x_train, y_train) in enumerate(data.train):
        classes = np.unique(y_train)
        train_start = perf_counter()
        model = None
        if len(classes) > 1:
            print(f'Fitting native local CatBoost, client {i + 1}/{len(data.train)}', flush=True)
            model = catboost.CatBoostClassifier(**options)
            model.fit(_numeric(x_train), y_train)
        fit_seconds = perf_counter() - train_start
        if model is None:
            write_json(out / f'client_{i}_constant.json', {'class': int(classes[0])})
        else:
            model.save_model(str(out / f'client_{i}.cbm'))

        score_start = perf_counter()
        orders = {route: allocations[i] for route, allocations in routings.items()}
        rows = np.unique(np.concatenate(list(orders.values())))
        voted = np.empty(len(rows), dtype=np.int32)
        if model is None:
            voted.fill(classes[0])
        else:
            for start in range(0, len(rows), 32768):
                batch = slice(start, start + 32768)
                voted[batch] = model.predict(_numeric(x_test[rows[batch]]),
                                             prediction_type='Class', thread_count=3).reshape(-1)
        for route, assigned in orders.items():
            predictions[route][assigned] = voted[np.searchsorted(rows, assigned)]
        timings.append(dict(client=i, train_rows=len(y_train), observed_train_classes=classes.tolist(),
                            test_rows_scored_for_both_routes=len(rows), fit_seconds=fit_seconds,
                            score_seconds=perf_counter() - score_start))
    write_json(out / 'fit.json', dict(version=catboost.__version__, seed=seed, device=device,
                                 hyperparameters=options, training_rows='own client TRAIN',
                                 prediction='native multiclass', exchanged_bytes=0, clients=timings))
    return predictions
