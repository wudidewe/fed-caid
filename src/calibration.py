"""Fit benign score thresholds for one frozen global alarm model on grouped CAL."""

import math

import numpy as np
from scipy.stats import binom


def _order_rank(n, target, confidence):
    """Smallest one-based rank with binomial upper-tail coverage at least confidence."""
    # For k=n-m the coverage is P[Binomial(n, target) > m]. The caller has
    # checked that even the maximum observation (m=0) is eligible.
    low, high = 0, n
    while high - low > 1:
        middle = (low + high) // 2
        if binom.sf(middle, n, target) >= confidence:
            low = middle
        else:
            high = middle
    return n - low


def fallback_policy(scores_by_client, target=.01, confidence=.95, bins=256):
    """Return local order thresholds and a donor-histogram cold-start policy.

    Every input vector contains only benign CAL holdout scores from the same
    global model. The targeted policy overrides the existing threshold only for
    clients with insufficient support. A recipient uses the frozen global model
    with the returned threshold. Alarm comparison follows the core strict > rule.

    The rank calculation assumes independent benign observations from a common
    score distribution. Repetitions, client heterogeneity and distribution shift
    limit its interpretation on these datasets. Donor calibration is a pooled
    working point and does not establish a receiver-specific FAR bound.
    """
    if not 0 < target < 1 or not 0 < confidence < 1:
        raise ValueError('Target FAR and confidence must be strictly between zero and one.')
    if type(bins) is not int or bins < 2:
        raise ValueError('The shared histogram requires at least two bins.')
    clients = [np.asarray(scores, dtype=np.float64) for scores in scores_by_client]
    if not clients:
        raise ValueError('At least one calibration client is required.')
    for scores in clients:
        if scores.ndim != 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError('Each client must provide a finite vector of benign probabilities in [0, 1].')

    minimum = math.ceil(math.log1p(-confidence) / math.log1p(-target))
    counts = [len(scores) for scores in clients]
    low_support = [n < minimum for n in counts]
    donors = [i for i, low in enumerate(low_support) if not low]
    recipients = [i for i, low in enumerate(low_support) if low]
    floor = .5
    pool = None
    pooled_rank = None
    edges = np.linspace(0, 1, bins + 1)
    total_hist = np.zeros(bins, dtype=np.int64)
    conservative = [1.] * len(clients)
    local_ranks = [None] * len(clients)
    for i in donors:
        scores = clients[i]
        rank = _order_rank(len(scores), target, confidence)
        local_ranks[i] = rank
        conservative[i] = max(floor, float(np.partition(scores, rank - 1)[rank - 1]))
        if recipients:
            # Upper-closed bins preserve ties at exact bin edges under q > t.
            indices = np.searchsorted(edges[1:], scores, side='left')
            total_hist += np.bincount(indices, minlength=bins)
    if recipients and donors:
        pooled_rank = _order_rank(int(total_hist.sum()), target, confidence)
        selected = np.searchsorted(np.cumsum(total_hist), pooled_rank, side='left')
        pool = max(floor, float(edges[selected + 1]))

    targeted = [None] * len(clients)
    for i in recipients:
        targeted[i] = conservative[i] = 1. if pool is None else pool
    uploads = len(donors) if recipients else 0
    broadcasts = len(recipients) if pool is not None else 0
    count_bytes = 8 * len(clients)
    hist_bytes = uploads * bins * np.dtype(np.int64).itemsize
    threshold_bytes = broadcasts * np.dtype(np.float64).itemsize
    return {
        'targeted_thresholds': targeted, 'conservative_thresholds': conservative,
        'low_support': low_support, 'donors': donors, 'recipients': recipients, 'counts': counts,
        'target_far': target, 'confidence': confidence, 'min_benign_rows': minimum,
        'bins': bins, 'floor': floor, 'local_ranks': local_ranks, 'pooled_rank': pooled_rank,
        'pooled_rows': int(total_hist.sum()), 'pooled_threshold': pool,
        'comparison': 'strict greater than',
        'communication': {
            'method': 'local simulation of cleartext histogram summation',
            'unit': 'logical application payload bytes',
            'support_count_upload_bytes': count_bytes,
            'histogram_upload_bytes': int(hist_bytes),
            'receiver_threshold_download_bytes': int(threshold_bytes),
            'total_bytes': int(count_bytes + hist_bytes + threshold_bytes),
            'excluded': 'Model distribution, packet framing and transport overhead.',
        },
    }
