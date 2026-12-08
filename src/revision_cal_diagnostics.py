"""Measure confidence on the fitting rows and extract recorded aggregation diagnostics."""

import math

import numpy as np

from .privacy_core import ClassScoreAdapter


SATURATION = 1 - 1e-6


def fit_saturation(client):
    """Count correct-class probabilities above the threshold within each CAL-fit population."""
    probabilities = np.asarray(client.cal_probabilities)
    labels = np.asarray(client.cal_labels)
    if probabilities.ndim != 2:
        raise ValueError('A CAL probability matrix is required')
    probabilities = ClassScoreAdapter(probabilities.shape[1])._probabilities(probabilities)
    if (labels.shape != (len(probabilities),) or labels.dtype.kind not in 'iu'
            or np.any(labels < 0) or np.any(labels >= probabilities.shape[1])):
        raise ValueError('Invalid CAL class labels')
    fit, holdout = map(np.asarray, client.cal_split)
    if (any(ix.ndim != 1 or ix.dtype.kind not in 'iu' or ix.size == 0 for ix in (fit, holdout))
            or not np.array_equal(np.sort(np.concatenate((fit, holdout))), np.arange(len(labels)))):
        raise ValueError('The archived primary CAL split must partition the client rows')
    fit_labels = labels[fit]
    saturated = probabilities[fit, fit_labels] >= SATURATION
    selections = (('all', np.ones(len(fit), dtype=bool)), ('benign', fit_labels == 0), ('attack', fit_labels > 0))
    rows = []
    for name, selected in selections:
        count = int(selected.sum())
        hits = int(np.count_nonzero(saturated & selected))
        rows.append({'population': name, 'rows': count, 'saturated_rows': hits,
                     'saturated_fraction': hits / count if count else None, 'saturation_threshold': SATURATION})
    return rows


def observed_round_rows(case, diagnostics):
    """Match each private full-branch report to the recorded public round and fitting row count."""
    settings = case['settings']
    if diagnostics['rounds'] != case['rounds']:
        raise ValueError('Public aggregation receipts differ between result and local diagnostics')
    public = [r for r in case['rounds'] if r['mode'] == 'full']
    private = [r for r in diagnostics['private_rounds'] if r['mode'] == 'full']
    expected_rounds = list(range(1, settings['rounds'] + 1))
    if any([r['round'] for r in group] != expected_rounds for group in (public, private)):
        raise ValueError('Full-branch rounds are missing, duplicated or out of order')
    counts = np.asarray([c['fit_class_counts'] for c in settings['cal_split_audit']['clients']])
    if counts.ndim != 2 or len(counts) != case['clients'] or counts.dtype.kind not in 'iu' or np.any(counts < 0):
        raise ValueError('Invalid primary CAL-fit class counts')
    total = int(counts.sum())
    benign = int(counts[:, 0].sum())
    rows = []
    for visible, local in zip(public, private, strict=True):
        clients = case['clients']
        if (local['cal_fit_rows'] != total or not total or local['saturation_threshold'] != SATURATION
                or local['secure_scale'] != settings['secure_scale'] or visible['clip'] != settings['clip']
                or visible['roster_size'] != clients or visible['fixed_point_scale'] != local['secure_scale']
                or visible['all_clients_accepted'] is not True):
            raise ValueError('CAL count, clipping, encoding or roster differs from the fitted case')
        fraction = local['base_true_class_saturation_fraction']
        saturated = round(fraction * total)
        if not (0 <= saturated <= total and math.isclose(fraction * total, saturated, abs_tol=1e-7, rel_tol=0)):
            raise ValueError('Recorded saturation fraction is inconsistent with its denominator')
        counts_keys = ('clients_clipped', 'clients_with_zero_encoded_delta', 'clients_with_exact_zero_delta')
        if any(type(local[k]) is not int or not 0 <= local[k] <= clients for k in counts_keys):
            raise ValueError('Invalid per-round client counts')
        rows.append({
            'dataset': case['dataset'], 'seed': case['seed'], 'mode': 'full', 'round': visible['round'],
            'clients': clients, 'adapter_steps_per_local_fit': settings['adapter_epochs'],
            'cal_fit_rows': total, 'cal_fit_benign_rows': benign, 'cal_fit_attack_rows': total - benign,
            'saturation_threshold': SATURATION, 'saturated_rows_all_classes': saturated,
            'saturated_fraction_all_classes': fraction,
            'upload_clip_l2': visible['clip'], 'encoding_scale': local['secure_scale'],
            **{k: local[k] for k in (*counts_keys, 'max_initial_gradient_l2', 'max_local_delta_l2',
                                      'max_quantization_l2_error', 'mean_nonzero_coordinate_fraction',
                                      'local_projection_steps', 'outcome')},
            'mean_update_l2': visible['mean_update_l2'], 'global_adapter_change_l2': visible['global_adapter_change_l2'],
        })
    return rows
