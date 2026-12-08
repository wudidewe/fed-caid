"""Detector and calibration settings used across all four datasets."""

DATASETS = ('CIC-IoV-2024', 'Car-Hacking', 'CIC-IDS-2017', 'CIC-UNSW-NB15')

CLIENTS = 3
ALPHA = 0.8

REFERENCE_PARAMETERS = {
    'clients': CLIENTS,
    'rounds': 3,
    'base_epochs': 5,
    'batch_size': 1024,
    'alpha': ALPHA,
    'prior_strength': 0.5,
    'target_far': 0.01,
    'threshold_floor': 0.5,
    'cal_fit_fraction': 0.5,
    'detector_lr': 0.002,
    'detector_weight_decay': 0.0001,
}
DATASET_PARAMETERS = {name: dict(REFERENCE_PARAMETERS) for name in DATASETS}
