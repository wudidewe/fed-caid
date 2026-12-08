"""Fresh, unweighted subtype forests. Tune the prior exponent on each receiver's uniform VAL."""

from dataclasses import dataclass, field
import json
import pickle
from time import perf_counter

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from src.exploratory_personalization import GLOBAL, PERSONAL
from src.revision_report import write_csv
from src.utils import hierarchical_decisions

from .training import PRIVATE, _predict_state


GAMMAS = (0., .05, .10, .15, .20, .25, .30)
FAMILIES = ('shared', 'local', 'private')
SETTINGS = dict(n_estimators=128, max_depth=16, min_samples_leaf=2,
                max_features=1.0, class_weight=None, n_jobs=2)
MATCHED = ('shared_forest', 'matched_local_forest', 'matched_local_tuned',
           'shared_uncorrected', 'local_uncorrected', 'tabm')
MODES = (*MATCHED, 'private_local_forest', 'fedavg_5')
SCORE_FAMILY = {**dict.fromkeys(MATCHED, 'matched'), 'private_local_forest': 'private', 'fedavg_5': 'global'}


@dataclass
class Heads:
    shared: list
    private: list
    counts: np.ndarray
    sizes: list
    # The uniform VAL predictions produced during tuning are already available for reporting.
    val_cache: dict = field(default_factory=dict, repr=False)


def fit_heads(data, fitted, args, case):
    """Train both coordinate systems from the current TRAIN rows only; save each fitted forest once."""
    folder = case / 'forests'
    folder.mkdir(parents=True, exist_ok=True)
    heads = Heads([], [], np.zeros((len(data.train), len(data.names) - 1), dtype=np.int64), [])
    costs, supports = [], []
    for client, (raw, y) in enumerate(data.train):
        active = y > 0
        attack_y = y[active]
        heads.counts[client] = np.bincount(attack_y, minlength=len(data.names))[1:]
        state = int(np.random.SeedSequence([args.seed, client]).generate_state(1)[0])
        for name, base, models in [('shared', PERSONAL, heads.shared), ('private', PRIVATE, heads.private)]:
            start = perf_counter()
            tree = None
            size = 0
            if len(attack_y):
                x = fitted[base][client][1](raw[active])
                tree = ExtraTreesClassifier(random_state=state, **SETTINGS).fit(x, attack_y)
                tree.n_jobs = 1
                path = folder / f'{name}_client{client}.pkl'
                with path.open('wb') as stream:
                    pickle.dump(tree, stream, protocol=5)
                    size = stream.tell()
                del x
            models.append(tree)
            if name == 'shared':
                heads.sizes.append(size)
            costs.append(dict(kind=name, client=client, attack_train_rows=len(attack_y),
                              random_state=state, fit_and_save_seconds=perf_counter() - start, serialized_bytes=size))
        supports.extend(dict(client=client, class_id=i, class_name=data.names[i], train_support=int(count))
                        for i, count in enumerate(heads.counts[client], 1))
    write_csv(case / 'forest_fit.csv', costs)
    write_csv(case / 'class_counts.csv', supports)
    return heads


def _prior(counts):
    total = counts.sum()
    return counts / total if total else np.zeros_like(counts, dtype=float)


def _vote(model, x, classes):
    if model is None or not len(x):
        return None
    result = np.zeros((len(x), classes - 1))
    result[:, model.classes_.astype(int) - 1] = model.predict_proba(x)
    return result


def _batch(raw, client, classes, fitted, locks, args, heads):
    personal = _predict_state(fitted[PERSONAL][client], raw, args, classes)
    global_p = _predict_state(fitted[GLOBAL][client], raw, args, classes)
    private = _predict_state(fitted[PRIVATE][client], raw, args, classes)
    policy = locks['policy']
    cold = policy['low_support'][client]
    cutoff = policy['targeted_thresholds'][client] if cold else locks['global'][client]
    main_gate = hierarchical_decisions(global_p if cold else personal, cutoff)
    global_gate = hierarchical_decisions(global_p, locks['global'][client])
    private_gate = hierarchical_decisions(private, locks[PRIVATE][client])
    active = main_gate['attack_alert']
    private_active = private_gate['attack_alert']
    gates = {'shared': active, 'local': active, 'private': private_active}
    scores = {'matched': main_gate['attack_score'], 'global': global_gate['attack_score'],
              'private': private_gate['attack_score']}
    tabm = np.where(active, 1 + personal[:, 1:].argmax(1), 0).astype(np.int16)
    bases = {'shared': tabm, 'local': tabm, 'private': private_gate['predicted'].astype(np.int16)}
    probabilities = dict.fromkeys(FAMILIES)
    if active.any():
        features = fitted[PERSONAL][client][1](raw[active])
        vote = np.zeros((len(features), classes - 1))
        participants = 0
        for sender, model in enumerate(heads.shared):
            dist = _vote(model, features, classes)
            if dist is not None:
                vote += dist
                participants += 1
            if sender == client:
                probabilities['local'] = dist
        if participants:
            probabilities['shared'] = vote / participants
    if private_active.any() and heads.private[client] is not None:
        x = fitted[PRIVATE][client][1](raw[private_active])
        probabilities['private'] = _vote(heads.private[client], x, classes)
    return gates, scores, bases, probabilities, global_gate['predicted']


def _labels(base, active, probability, prior, gamma):
    """Use the frozen neural subtype as the fallback when no forest is available."""
    if probability is None:
        return base
    multiplier = np.zeros_like(prior, dtype=float)
    supported = prior > 0
    multiplier[supported] = prior[supported] ** (-gamma)
    labels = base.copy()
    labels[active] = 1 + np.argmax(probability * multiplier, axis=1)
    return labels


def _macro(truth, predicted, classes):
    matrix = np.bincount(truth.astype(np.int64) * classes + predicted, minlength=classes**2).reshape(classes, classes)
    support = matrix.sum(axis=1)
    exists = support > 0
    if exists.sum() < 2:
        return None
    return float(np.mean(2 * matrix.diagonal()[exists] / (support + matrix.sum(axis=0))[exists]))


def _priors(heads, client):
    pooled = _prior(heads.counts.sum(axis=0))
    return {'shared': pooled, 'local': pooled, 'private': _prior(heads.counts[client])}


def _assemble(candidates, selected, tabm, fedavg):
    return {'shared_forest': candidates['shared'][selected['shared']],
            'matched_local_forest': candidates['local'][selected['shared']],
            'matched_local_tuned': candidates['local'][selected['local']],
            'shared_uncorrected': candidates['shared'][0.], 'local_uncorrected': candidates['local'][0.],
            'private_local_forest': candidates['private'][selected['private']], 'tabm': tabm, 'fedavg_5': fedavg}


def select_gammas(data, fitted, locks, args, heads, case):
    """Lock the three receiver policies before TEST. Ties and undefined VAL scores prefer gamma=0."""
    x, y = data.evaluation['val']
    classes = len(data.names)
    selected = {arm: [] for arm in FAMILIES}
    rows = []
    for client, pos in enumerate(data.routes['val']['uniform']):
        priors = _priors(heads, client)
        candidates = {arm: {g: np.empty(len(pos), dtype=np.int16) for g in GAMMAS} for arm in FAMILIES}
        tabm, global_labels = (np.empty(len(pos), dtype=np.int16) for _ in range(2))
        scores = {k: np.empty(len(pos), dtype=float) for k in ('matched', 'private', 'global')}
        for start in range(0, len(pos), 32768):
            batch = slice(start, start + 32768)
            active, q, base, votes, fedavg = _batch(x[pos[batch]], client, classes, fitted, locks, args, heads)
            global_labels[batch] = fedavg
            tabm[batch] = base['shared']
            for k, v in q.items():
                scores[k][batch] = v
            for arm in FAMILIES:
                for gamma in GAMMAS:
                    candidates[arm][gamma][batch] = _labels(base[arm], active[arm], votes[arm], priors[arm], gamma)
        best = {}
        for arm in FAMILIES:
            best[arm], best_score = 0., -1.
            for gamma, pred in candidates[arm].items():
                value = _macro(y[pos], pred, classes)
                if value is not None and value > best_score:
                    best[arm], best_score = gamma, value
                rows.append(dict(client=client, mode=arm, gamma=gamma, val_rows=len(pos), macro_f1=value))
            selected[arm].append(best[arm])
        heads.val_cache[client] = _assemble(candidates, best, tabm, global_labels), scores
    write_csv(case / 'gamma_validation.csv', rows)
    with (case / 'gammas.json').open('w', encoding='utf-8') as stream:
        json.dump(dict(grid=GAMMAS, selected=selected, role='uniform VAL', objective='observed-class macro F1',
                       ties='smallest exponent', prior_source='TRAIN attacks', private_prior='receiver TRAIN attacks'),
                  stream, indent=2)
    return selected


def predict_role(data, fitted, locks, args, heads, gammas, role):
    """Evaluate both routings; a row assigned to the same client by both is scored only once."""
    x, y = data.evaluation[role]
    routes = data.routes[role]
    predictions = {r: {mode: np.empty(len(y), np.int16) for mode in MODES} for r in routes}
    scores = {r: {mode: np.empty(len(y)) for mode in ('matched', 'private', 'global')} for r in routes}
    owners = {r: np.empty(len(y), np.int16) for r in routes}
    for route, rosters in routes.items():
        for i, pos in enumerate(rosters):
            owners[route][pos] = i
    for i, uniform in enumerate(routes['uniform']):
        selected = {arm: gammas[arm][i] for arm in FAMILIES}
        priors = _priors(heads, i)
        skew = routes['label_skew'][i]
        other = skew[owners['uniform'][skew] != i]
        for route_part, positions in [('uniform', uniform), ('additional', other)]:
            for start in range(0, len(positions), 32768):
                chunk = slice(start, start + 32768)
                pos = positions[chunk]
                if role == 'val' and route_part == 'uniform' and i in heads.val_cache:
                    cached_y, cached_q = heads.val_cache[i]
                    labels = {k: v[chunk] for k, v in cached_y.items()}
                    q = {k: v[chunk] for k, v in cached_q.items()}
                else:
                    active, q, base, votes, fedavg = _batch(x[pos], i, len(data.names), fitted, locks, args, heads)
                    required = {'shared': (0., selected['shared']), 'local': (0., selected['local'], selected['shared']),
                                'private': (selected['private'],)}
                    candidates = {arm: {g: _labels(base[arm], active[arm], votes[arm], priors[arm], g)
                                        for g in set(required[arm])} for arm in FAMILIES}
                    labels = _assemble(candidates, selected, base['shared'], fedavg)
                for route in routes:
                    mask = owners[route][pos] == i
                    target = pos[mask]
                    for name, values in labels.items():
                        predictions[route][name][target] = values[mask]
                    for name, values in q.items():
                        scores[route][name][target] = values[mask]
    if role == 'val':
        heads.val_cache.clear()
    return predictions, scores
