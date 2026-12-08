"""Describe attack subtype margins on frozen, fixed-alarm VAL predictions."""

import numpy as np

from .privacy_core import ClassScoreAdapter
from .revision_adaptation import _fixed_alarm_labels


_BASE, _LOCAL, _FULL = 'base_threshold', 'fixed_base_local', 'fixed_base_full'
_TOLERANCE = 1e-12  # Exclude ties and floating point boundary cases from certificates.


def _labels(values, n, classes):
    values = np.asarray(values)
    if (values.shape != (n,) or not np.issubdtype(values.dtype, np.integer)
            or np.any((values < 0) | (values >= classes))):
        raise ValueError('Expected an aligned vector of integer class labels')
    return values


def _summarize(gaps, actual, left, right, bound, radius_bound):
    count = len(actual)
    changes = left != right
    if gaps is None:  # One attack class has no runner up.
        gaps = np.empty(0, dtype=np.float64)
        certified = np.zeros(count, dtype=bool)
    else:
        certified = gaps > bound + _TOLERANCE
    if np.any(certified & changes):
        raise ValueError('A recorded subtype change violates the fitted vector margin bound')
    return {
        'eligible_alarms': count, 'subtype_changes': int(changes.sum()),
        'corrected': int(np.sum(changes & (right == actual))),
        'made_incorrect': int(np.sum(changes & (left == actual))),
        'margin_rows': len(gaps), 'near_ties': int(np.sum(gaps <= _TOLERANCE)),
        'gap_median': float(np.median(gaps)) if len(gaps) else None,
        'gap_mean': float(np.mean(gaps)) if len(gaps) else None,
        'above_fitted_bound': int(certified.sum()),
        'above_radius_bound': int(np.sum(gaps > radius_bound + _TOLERANCE)),
    }


def validation_margin_rows(probabilities, actual, predictions, local_vector, full_vector, *, dataset, seed, client):
    """Report three paired contrasts using the fixed detector alarm on one VAL client.

    The gap is the leading attack logit minus the runner up under the starting
    branch. For the detector, use the adapter's input log floor to preserve a
    valid bound even when small raw probabilities collapse to a tie. Only the
    original detector probabilities and fitted coordinates enter this calculation.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError('Expected VAL probabilities with benign and attack columns')
    n, classes = p.shape
    adapter = ClassScoreAdapter(classes)
    adapter._probabilities(p)
    actual = _labels(actual, n, classes)
    modes = {_mode: _labels(predictions[_mode], n, classes) for _mode in (_BASE, _LOCAL, _FULL)}
    alert = modes[_BASE] > 0
    if any(np.any((labels > 0) != alert) for labels in modes.values()):
        raise ValueError('All three branches must use the same recorded alarm mask')
    actual = actual[alert]
    p = p[alert]
    modes = {mode: labels[alert] for mode, labels in modes.items()}
    base = modes[_BASE]
    if not np.array_equal(base, 1 + p[:, 1:].argmax(axis=1)):
        raise ValueError('Recorded detector subtype labels do not match its VAL probabilities')

    # Use the same projection and class transform as deployment. In particular
    # the first attack class in the public order wins an exact probability tie.
    coords = {_BASE: np.zeros(classes - 1)}
    bias = {_BASE: np.zeros(classes)}
    for mode, vector in ((_LOCAL, local_vector), (_FULL, full_vector)):
        adapter.set_vector(vector)
        coords[mode] = adapter.get_vector()
        bias[mode] = (adapter.basis @ adapter.theta).detach().cpu().numpy()
        if not np.array_equal(modes[mode], _fixed_alarm_labels(base, adapter.transform(p))):
            raise ValueError(f'Recorded {mode} subtype labels do not match its fitted vector')

    # A shared softmax normalization cancels in each within-row logit gap.
    attack_logits = np.log(np.clip(p[:, 1:], 1e-12, 1.0))
    root_two = float(np.sqrt(2.0))
    results = []
    for first, second in ((_BASE, _LOCAL), (_LOCAL, _FULL), (_BASE, _FULL)):
        norm = float(np.linalg.norm(coords[second] - coords[first]))
        bound = root_two * norm
        radius_bound = root_two * adapter.RADIUS * (2 if first == _LOCAL else 1)
        gaps = None
        if classes > 2:
            top = np.partition(attack_logits + bias[first][1:], -2, axis=1)[:, -2:]
            gaps = top[:, 1] - top[:, 0]
        for population, selection in (('all_alarms', slice(None)), ('true_attack_alarms', actual > 0)):
            results.append({
                'dataset': dataset, 'seed': int(seed), 'client': int(client), 'role': 'val',
                'from_mode': first, 'to_mode': second, 'population': population,
                'client_val_rows': n, 'fixed_alarm_rows': len(base), 'attack_classes': classes - 1,
                'coordinate_difference_l2': norm, 'fitted_bound': bound, 'radius_bound': radius_bound,
                'certificate_tolerance': _TOLERANCE,
                **_summarize(None if gaps is None else gaps[selection], actual[selection],
                             modes[first][selection], modes[second][selection], bound, radius_bound),
            })
    return results
