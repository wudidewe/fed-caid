"""Match the primary NB15 time study to the archived single-output configurations."""

from collections import defaultdict
from pathlib import Path

from .revision_report import summarize
from .revision_reserved_test import METRICS, _digest
from .revision_run import SEEDS
from .revision_temporal import DATASET
from .revision_v12 import _bindings, _hash, _read


REFERENCE = Path(__file__).parent / 'fedcaid_resources' / 'nb15_temporal_reference.json'
ROLES = ('test', 'test_unique_unseen')
MODE_PAIRS = {'base_threshold': 'base_threshold', 'fixed_base_local': 'local_only', 'fixed_base_full': 'full'}


def build_reference(stage):
    """Extract aggregate scores and input identities from the verified historical stage."""
    stage = Path(stage)
    receipt = _read(stage / 'stage_complete.json')
    if not (receipt['status'] == 'completed' and receipt['synthetic_only'] is False
            and receipt['datasets'] == [DATASET] and receipt['protocols'] == ['temporal_purged']
            and receipt['test_evaluated'] is True and receipt['seeds'] == list(SEEDS)
            and receipt['cases'] == len(SEEDS)):
        raise ValueError('Expected the completed five-seed NB15 temporal stage')
    prefix = f'{DATASET}/temporal/'
    audit_name = prefix + 'data_audit.json'
    case_files = {s: prefix + f'supplement_temporal/seed_{s}/result.json' for s in SEEDS}
    files = ['run.json', audit_name, *case_files.values()]
    if _bindings(stage, files) != {f: receipt['artifacts'][f] for f in files}:
        raise ValueError('Historical temporal stage artifacts changed')
    audit = _read(stage / audit_name)
    run = _read(stage / 'run.json')
    support = {'test': audit['role_class_support']['test'],
               'test_unique_unseen': audit['exact_feature_audit']['test_exact_input_unseen_deduplicated']}
    cases = {}
    for seed, filename in case_files.items():
        case = _read(stage / filename)
        settings = case['settings']
        if ((case['dataset'], case['protocol'], case['scenario'], case['seed'], case['clients'], case['alpha'])
                != (DATASET, 'temporal', 'supplement_temporal', seed, 3, 0.8)
                or settings['detector_tabm_ensemble'] != 4 or settings.get('portable_detector')
                or not settings['temporal_purge_exact']):
            raise ValueError('Historical settings do not identify the single-output time study')
        scores = {r: {} for r in ROLES}
        for row in case['evaluations']:
            role, mode = row['role'], row['mode']
            if role not in ROLES or mode not in MODE_PAIRS.values():
                continue
            if mode in scores[role] or {c['class']: c['support'] for c in row['per_class']} != support[role]:
                raise ValueError('Historical score rows or support differ from the time audit')
            scores[role][mode] = {m: row['metrics'][m] for m in METRICS}
        if any(set(s) != set(MODE_PAIRS.values()) for s in scores.values()):
            raise ValueError('Historical comparison does not contain all three branches')
        cases[str(seed)] = {'partition_sha256': case['partition_sha256'], 'metrics': scores}
    return {
        'schema': 1, 'dataset': DATASET, 'stage_sha256': _hash(stage / 'stage_complete.json'),
        'audit_sha256': _digest(audit), 'support': support, 'cases': cases,
        'selector_sources': {name: run['source_sha256'][name] for name in ('revision_data.py', 'revision_temporal.py')},
    }


def verify_reference_audit(audit):
    """The original stage retained role fingerprints and selector code, but no per-row predictions."""
    ref = _read(REFERENCE)
    if _digest(audit) != ref['audit_sha256']:
        raise ValueError('Historical and current NB15 time splits or ordered source rows differ')
    if _bindings(Path(__file__).parent, ref['selector_sources']) != ref['selector_sources']:
        raise ValueError('Temporal row selection changed since the archived comparison')


def verify_reference_roster(seed, partition_sha256):
    """Match ordered client routing, including the later TEST records."""
    ref = _read(REFERENCE)['cases']
    if str(seed) not in ref or ref[str(seed)]['partition_sha256'] != partition_sha256:
        raise ValueError(f'Client allocation differs from the historical time study for seed {seed}')


def compare_reference(cases):
    """Pair whole configurations by seed on the full and unique later-day populations."""
    ref = _read(REFERENCE)
    if sorted(c['seed'] for c in cases) != sorted(SEEDS):
        raise ValueError('Compare only after all five temporal seeds have completed')
    rows = []
    for case in cases:
        seed = case['seed']
        if case['dataset'] != DATASET:
            raise ValueError('The temporal reference is for CIC-UNSW-NB15')
        verify_reference_roster(seed, case['partition_sha256'])
        observed = {}
        for e in case['evaluations']:
            role, dual = e['role'], e['mode']
            if role not in ROLES or dual not in MODE_PAIRS:
                continue
            if (role, dual) in observed or {c['class']: c['support'] for c in e['per_class']} != ref['support'][role]:
                raise ValueError('Duplicate evaluation or different later-day class support')
            observed[role, dual] = e['metrics']
        for role in ROLES:
            for dual, single in MODE_PAIRS.items():
                if (role, dual) not in observed:
                    raise ValueError('Missing later-day dual-head evaluation')
                for metric in METRICS:
                    old = ref['cases'][str(seed)]['metrics'][role][single][metric]
                    new = observed[role, dual][metric]
                    rows.append({
                        'dataset': DATASET, 'role': role, 'seed': seed, 'single_output_mode': single,
                        'dual_head_mode': dual, 'metric': metric, 'single_output_fraction': old,
                        'dual_head_fraction': new,
                        'dual_minus_single_pp': 100 * (new - old) if old is not None and new is not None else None,
                    })
    return rows


def reference_summary(rows):
    """Summarize within-seed differences in percentage points on one capture."""
    groups = defaultdict(list)
    for row in rows:
        key = (row['role'], row['single_output_mode'], row['dual_head_mode'], row['metric'])
        value = row['dual_minus_single_pp']
        groups[key].append(None if value is None else value / 100)
    result = []
    for (role, single, dual, metric), deltas in groups.items():
        stats = summarize(deltas, bounds=(-1, 1))
        result.append({'dataset': DATASET, 'role': role, 'single_output_mode': single, 'dual_head_mode': dual,
                       'metric': metric, 'paired_seeds': stats['seeds_with_metric'],
                       **{k + '_pp': 100 * stats[k] if stats[k] is not None else None
                          for k in ('mean', 'seed_sd', 'ci95_low', 'ci95_high')}})
    return result
