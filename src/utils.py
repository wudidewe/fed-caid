"""Shared model, preprocessing, calibration and evaluation methods."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from .vendor.rtdl_num_embeddings import PiecewiseLinearEmbeddings
from .vendor.tabm import TabM

# Preserve historical checkpoint lookups after the module rename.
sys.modules.setdefault('Utils', sys.modules[__name__])
core = sys.modules[__name__]

NEURAL_KINDS = ('ple_cross',)
PLE_BOUNDARY_POLICIES = ('clip_to_train_edges', 'extrapolate')
PLE_BOUNDARY_VERSION = 'train_edges_v1'
TABM_BASE_ENSEMBLE_SIZE = 4
TABM_ATTENTION_ENSEMBLE_SIZE = 8
CAN_ID_MASK_PROBABILITY = 0.10


class LowRankCross(nn.Module):
    """DCN-V2 form: z_next = z + z0 * (U V^T z + bias)."""

    def __init__(self, width, rank=16):
        super().__init__()
        if width < 1 or rank < 1 or rank > width:
            raise ValueError('Cross rank must be positive and no larger than input width')
        self.project_in = nn.Linear(width, rank, bias=False)
        self.project_out = nn.Linear(rank, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))
        # Identity start preserves the base model's initial predictions.
        nn.init.zeros_(self.project_out.weight)

    def forward(self, original, current):
        """Apply one low rank cross update to the current features using the original feature tensor."""
        return current + original * (self.project_out(self.project_in(current)) + self.bias)


class CrossTabM(nn.Module):
    """Shared numerical embedding -> two rank16 crosses -> unchanged TabM."""

    def __init__(
        self, base, bins=None, *, ple_boundary_policy='clip_to_train_edges', feature_attention=False,
        can_id_training=None,
    ):
        super().__init__()
        if base.num_module is None or base.cat_module is not None:
            raise ValueError('CrossTabM requires numeric PLE input only')
        self.base = base
        self.input_features, embedding_width = base.num_module.get_output_shape()
        self.width = self.input_features * embedding_width
        if ple_boundary_policy not in PLE_BOUNDARY_POLICIES:
            raise ValueError('Unknown PLE boundary policy')
        if bins is None:
            raise ValueError('TRAIN-fitted PLE bins required for boundary handling')
        self.ple_boundary_policy = ple_boundary_policy
        # Bounds are derived from the separately saved TRAIN bins. Nonpersistent
        # buffers preserve strict loading of historical checkpoints without new keys.
        self.register_buffer('ple_train_lower', torch.stack([b[0] for b in bins]), persistent=False)
        self.register_buffer('ple_train_upper', torch.stack([b[-1] for b in bins]), persistent=False)
        self.register_buffer(
            'ple_min_bin_width',
            torch.stack([b.diff().min() for b in bins]),
            persistent=False,
        )
        # Additional parameters must not change the base/dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.cross_layers = nn.ModuleList([LowRankCross(self.width, 16) for _ in range(2)])
            self.feature_attention = (
                nn.MultiheadAttention(embedding_width, num_heads=2, batch_first=True) if feature_attention else None
            )
            if self.feature_attention is not None:
                self.attention_norm = nn.LayerNorm(embedding_width)
                self.attention_scale = nn.Parameter(torch.tensor(0.1))
        if can_id_training is None:
            self.register_buffer('can_id_values', None, persistent=False)
        else:
            values = torch.as_tensor(can_id_training, dtype=torch.float32, device='cpu')
            if values.ndim != 1 or not len(values) or not bool(torch.isfinite(values).all()):
                raise ValueError('CAN ID masking requires finite TRAIN identifiers')
            self.register_buffer('can_id_values', values.unique(sorted=True), persistent=False)
            self.unknown_can_id_token = nn.Parameter(torch.zeros(embedding_width))

    def apply_cross(self, original):
        """Apply the cross layers to the original embedded features and return the resulting tensor."""
        current = original
        for layer in self.cross_layers:
            current = layer(original, current)
        return current

    def prepare_ple_input(self, x):
        """Return numerical input after applying the configured boundary policy and TRAIN bin limits."""
        if self.ple_boundary_policy == 'clip_to_train_edges':
            return torch.maximum(torch.minimum(x, self.ple_train_upper), self.ple_train_lower)
        return x

    def _embed(self, x):
        """Apply residual attention across the numeric feature tokens of each record."""
        tokens = self.base.num_module(self.prepare_ple_input(x))
        if self.can_id_values is not None:
            ids = x[:, 0].contiguous()
            at = torch.searchsorted(self.can_id_values, ids).clamp_max(len(self.can_id_values) - 1)
            # Preprocessing clips at 12, where distinct raw IDs may become indistinguishable.
            unknown = (self.can_id_values[at] != ids) | (ids.abs() >= 12)
            if self.training:
                unknown = unknown | (torch.rand(len(ids), device=ids.device) < CAN_ID_MASK_PROBABILITY)
            first = torch.where(unknown[:, None], self.unknown_can_id_token, tokens[:, 0, :])
            tokens = torch.cat((first[:, None, :], tokens[:, 1:, :]), dim=1)
        if self.feature_attention is not None:
            normalized = self.attention_norm(tokens)
            attended, _ = self.feature_attention(normalized, normalized, normalized, need_weights=False)
            tokens = tokens + self.attention_scale * attended
        return tokens.flatten(1)

    def forward(self, x):
        """Return per member class logits for a matrix of numerical feature rows."""
        if x.ndim != 2 or x.shape[1] != self.input_features:
            raise ValueError('CrossTabM requires a 2D numerical feature matrix')
        embedded = self._embed(x)
        hidden = self.base.backbone(self.base.ensemble_view(self.apply_cross(embedded)))
        return self.base.output(hidden)

    @torch.no_grad()
    def diagnostics(self, x):
        """Return cross layer size, parameter norms and mean relative residual for the supplied input without
        gradients.
        """
        embedded = self._embed(x)
        crossed = self.apply_cross(embedded)
        return {
            'layers': 2,
            'rank': 16,
            'embedded_width': self.width,
            'parameter_count': sum(p.numel() for p in self.cross_layers.parameters()),
            'out_projection_norms': [float(layer.project_out.weight.norm()) for layer in self.cross_layers],
            'bias_norms': [float(layer.bias.norm()) for layer in self.cross_layers],
            'mean_relative_residual_norm': float(
                ((crossed - embedded).norm(dim=1) / (embedded.norm(dim=1) + 1e-8)).mean()
            ),
        }


class TrainingFiniteMonitor:
    """Accumulate loss/gradient checks on-device; synchronize at progress boundaries."""

    def __init__(self, device, context):
        self.finite = torch.ones((), dtype=torch.bool, device=device)
        self.max_gradient_norm = torch.zeros((), dtype=torch.float64, device=device)
        self.context = context

    def observe(self, loss, gradient_norm):
        """Update the finiteness flag and maximum gradient norm from the supplied loss and norm tensors."""
        self.finite.logical_and_(torch.isfinite(loss.detach()) & torch.isfinite(gradient_norm.detach()))
        self.max_gradient_norm = torch.maximum(self.max_gradient_norm, gradient_norm.detach().double())

    def check(self):
        """Raise FloatingPointError if any observed loss or gradient norm was nonfinite."""
        if not bool(self.finite):
            raise FloatingPointError(f'Nonfinite {self.context} loss or gradient')


@torch.no_grad()
def ple_input_diagnostics(model, x, *, max_rows=4096, batch_size=512):
    """Audit a deterministic feature-only sample; never fit bounds on this input.

    The sampled maximum is a diagnostic, not a guaranteed maximum over all rows.
    Selecting spaced row positions consumes no RNG and cannot change training.
    """
    if not isinstance(model, CrossTabM):
        return {'available': False, 'reason': 'model does not expose CrossTabM PLE'}
    if max_rows < 1 or batch_size < 1:
        raise ValueError('Positive PLE diagnostic sample and batch sizes required')
    indices = np.linspace(0, len(x) - 1, min(len(x), max_rows), dtype=np.int64)
    device = model.ple_train_lower.device
    below = above = rows_outside = 0
    maximum = 0.0
    all_finite = True
    for start in range(0, len(indices), batch_size):
        values = torch.as_tensor(np.asarray(x)[indices[start : start + batch_size]], device=device)
        low, high = values < model.ple_train_lower, values > model.ple_train_upper
        below += int(low.sum())
        above += int(high.sum())
        rows_outside += int((low | high).any(dim=1).sum())
        encoded = model.base.num_module.impl(model.prepare_ple_input(values))
        all_finite = all_finite and bool(torch.isfinite(encoded).all())
        maximum = max(maximum, float(encoded.abs().max()))
    count = len(indices)
    return {
        'available': True,
        'ple_boundary_policy': model.ple_boundary_policy,
        'ple_boundary_version': PLE_BOUNDARY_VERSION,
        'bounds_source': 'TRAIN-fitted PLE bin edges; no evaluation refitting',
        'train_lower': model.ple_train_lower.cpu().tolist(),
        'train_upper': model.ple_train_upper.cpu().tolist(),
        'minimum_bin_width_by_feature': model.ple_min_bin_width.cpu().tolist(),
        'minimum_bin_width': float(model.ple_min_bin_width.min()),
        'input_rows': len(x),
        'sample_rows': count,
        'sampling': 'deterministic evenly spaced row positions, at most 4096 by default',
        'sample_values_below_train_edges': below,
        'sample_values_above_train_edges': above,
        'sample_rows_outside_train_edges': rows_outside,
        'sample_outside_row_fraction': rows_outside / count if count else None,
        'sample_encoding_abs_max': maximum if count and all_finite else None,
        'sample_encoding_all_finite': all_finite,
    }


def sha(path):
    """Return the hexadecimal SHA256 digest of the file at the supplied path."""
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_json(path, value):
    """Write the value to the given path as UTF-8 JSON and reject nonfinite numbers."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def seed(seed_value=42):
    """Set the Python, NumPy and PyTorch random states and select deterministic cuDNN settings and CPU thread count.
    """
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def probabilities(logp, temperature=1.0):
    """Return rowwise softmax probabilities from log scores scaled by the supplied temperature."""
    z = np.asarray(logp, dtype=float) / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def log_prediction(model, x, device, batch=1024):
    """Set the model to evaluation mode and return log class probabilities for input rows scored in device batches.
    """
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            logits = model(torch.as_tensor(x[start : start + batch], device=device))
            logp = logits.softmax(-1).mean(1).clamp_min(1e-12).log() if logits.ndim == 3 else logits.log_softmax(-1)
            result.append(logp.cpu().numpy())
    return np.concatenate(result)


class Transform:
    """TRAIN median; neural inputs additionally use TRAIN z-score and clip12."""

    def fit(self, x, neural=True):
        """Fit imputation and scaling statistics from the TRAIN feature matrix and return this transform.

        Enable neural preprocessing to apply standardization and clipping during transformation.
        """
        if x.ndim != 2 or not len(x) or not x.shape[1]:
            raise ValueError('Nonempty TRAIN matrix required')
        finite = np.where(np.isfinite(x), x, np.nan)
        self.median = np.nan_to_num(pd.DataFrame(finite).median().to_numpy(), nan=0).astype(np.float32)
        filled = np.where(np.isfinite(x), x, self.median).astype(np.float64)
        self.mean, self.scale = filled.mean(0), filled.std(0)
        self.scale[self.scale < 1e-6] = 1
        self.neural = neural
        return self

    def __call__(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.median):
            raise ValueError('Transform width differs')
        filled = np.where(np.isfinite(x), x, self.median)
        return (np.clip((filled - self.mean) / self.scale, -12, 12) if self.neural else filled).astype(np.float32)

    def state(self):
        """Return the fitted medians, means, scales and preprocessing mode as a serializable state."""
        return {
            'median': self.median.tolist(),
            'mean': self.mean.tolist(),
            'scale': self.scale.tolist(),
            'neural': self.neural,
        }

    @classmethod
    def restore(cls, state):
        """Return a transform reconstructed from the saved state dictionary."""
        obj = cls()
        obj.median, obj.mean, obj.scale = (np.asarray(state[k]) for k in ('median', 'mean', 'scale'))
        obj.neural = state['neural']
        return obj


def make_model(
    d, classes, kind, x=None, bins=None, *, ple_boundary_policy='clip_to_train_edges', feature_attention=False,
    can_id_training=None,
):
    """Build a detector with the declared feature and class counts, and return the model and its embedding bins.

    Reuse supplied bins or fit them on numerical TRAIN inputs. The boundary policy governs later scoring.
    """
    if kind not in NEURAL_KINDS:
        raise ValueError('Unknown neural model')
    if type(feature_attention) is not bool:
        raise ValueError('Feature attention must be a boolean setting')

    if bins is None:
        if x is None or x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('TRAIN-only finite PLE input required')
        q = torch.quantile(torch.as_tensor(x), torch.linspace(0, 1, 17), dim=0).T
        bins = []
        for column in q:
            edges = column.unique().contiguous()
            if len(edges) == 1:
                edges = torch.tensor([float(edges[0]) - 0.5, float(edges[0]) + 0.5], dtype=torch.float32)
            bins.append(edges)
    if len(bins) != d or any(len(b) < 2 or not torch.isfinite(b).all() or not (b.diff() > 0).all() for b in bins):
        raise ValueError('Invalid saved PLE bins')
    model = TabM.make(
        n_num_features=d,
        d_out=classes,
        n_blocks=2,
        d_block=64,
        k=TABM_ATTENTION_ENSEMBLE_SIZE if feature_attention else TABM_BASE_ENSEMBLE_SIZE,
        dropout=0.1,
        num_embeddings=PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version='B'),
    )
    return CrossTabM(
        model, bins, ple_boundary_policy=ple_boundary_policy, feature_attention=feature_attention,
        can_id_training=can_id_training,
    ), bins


def classification_losses(logits, labels, weights=None):
    """Return per row cross entropy averaged over ensemble members, with optional weights indexed by label."""
    if logits.ndim == 2:
        logits = logits[:, None, :]
    b, k, c = logits.shape
    loss = (
        functional.cross_entropy(logits.reshape(b * k, c), labels[:, None].expand(-1, k).reshape(-1), reduction='none')
        .reshape(b, k)
        .mean(1)
    )
    return loss if weights is None else loss * weights[labels]


def load_development(path):
    """Load only the pre-existing development roles, never TEST/confirmation."""
    from .data_io import load_data, read_json

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        expected = {'class_names', 'feature_names'} | {
            f'{xy}_{r}' for xy in ('X', 'y') for r in ('train', 'val', 'cal')
        }
        if set(archive.files) != expected:
            raise ValueError('Development archive must contain exactly TRAIN, VAL, CAL and their metadata')
    preparation = path.parent / 'preparation.json'
    if preparation.exists():
        audit = read_json(preparation)
        if audit['data_sha256'] != sha(path):
            raise ValueError('Frozen development cache hash differs')
        identities = path.parent / 'selected_train_identities.npz'
        if not identities.exists() or audit['identity_sha256'] != sha(identities):
            raise ValueError('Frozen TRAIN identity cache differs')
    return load_data(path)


def cached_train_log_prior(y, classes):
    """Local TRAIN only; absent classes receive no artificial prior boost."""
    y = np.asarray(y)
    if (
        type(classes) is not int
        or classes < 2
        or y.ndim != 1
        or not np.issubdtype(y.dtype, np.integer)
        or not len(y)
        or (y < 0).any()
        or (y >= classes).any()
    ):
        raise ValueError('Nonempty integer TRAIN labels in the public class space required')
    counts = np.bincount(y, minlength=classes)
    if len(counts) != classes or counts.sum() == 0:
        raise ValueError('Nonempty TRAIN labels in the public class space required')
    prior = (counts + 0.5) / (counts.sum() + 0.5 * classes)
    return np.where(counts > 0, np.log(prior), 0.0).astype(np.float64)


def empirical_alarm_threshold(p, y, target_far=0.01, floor=0.5, min_benign_rows=0, insufficient_policy='floor'):
    """Benign CAL holdout quantile with a small-sample support guard.

    A 1% quantile estimated from a few hundred benign rows is unstable and can
    land near 1.0, suppressing almost every attack.  When the benign holdout is
    below ``min_benign_rows``, use the declared floor for fixed-threshold
    diagnosis or disable the alert gate for the conservative operating point.
    This controls an empirical CAL operating point, not the future FAR.
    """
    if not 0 < target_far < 1 or not 0 <= floor <= 1:
        raise ValueError('Invalid target FAR or threshold floor')
    if type(min_benign_rows) is not int or min_benign_rows < 0:
        raise ValueError('Minimum benign rows must be a nonnegative integer')
    if insufficient_policy not in ('floor', 'disable'):
        raise ValueError('Invalid insufficient benign support policy')
    y = np.asarray(y)
    q = np.clip(np.asarray(p)[:, 1:].sum(1), 0.0, 1.0)
    if len(q) != len(y):
        raise ValueError('Calibration rows differ')
    benign = q[y == 0]
    if len(benign) and len(benign) >= min_benign_rows:
        threshold = max(floor, float(np.quantile(benign, 1 - target_far, method='higher')))
        fallback = False
    elif len(benign):
        threshold, fallback = (1.0 if insufficient_policy == 'disable' else float(floor)), True
    else:
        threshold, fallback = 1.0, True
    if not len(benign):
        rule = 'no_benign_support_disabled'
    elif fallback:
        rule = (
            'insufficient_benign_support_floor_fallback'
            if insufficient_policy == 'floor'
            else 'insufficient_benign_support_disabled'
        )
    else:
        rule = 'empirical_benign_holdout_quantile_higher'
    return threshold, {
        'threshold': threshold,
        'target_far': target_far,
        'benign_holdout_rows': len(benign),
        'threshold_floor': floor,
        'min_benign_rows': min_benign_rows,
        'calibration_far': float((benign > threshold).mean()) if len(benign) else None,
        'calibration_rule': rule,
        'insufficient_benign_policy': insufficient_policy,
        'alert_gate_disabled_for_support': bool(fallback and threshold == 1.0),
        'insufficient_benign_support': fallback and bool(len(benign)),
        'formal_conformal_guarantee': False,
        'no_benign_fallback': not bool(len(benign)),
    }


def hierarchical_decisions(p, threshold=0.5, attack_subtype_scores=None):
    """Return binary attack scores and alerts, attack subtype labels and final multiclass predictions.

    Apply a scalar or per row threshold to the attack score. Optional subtype scores select labels only after an
    alert.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all():
        raise ValueError('Finite multiclass probabilities required')
    threshold = np.broadcast_to(np.asarray(threshold, dtype=float), (len(p),))
    if not np.isfinite(threshold).all() or ((threshold < 0) | (threshold > 1)).any():
        raise ValueError('Thresholds must be finite probabilities')
    q = np.clip(p[:, 1:].sum(1), 0.0, 1.0)
    alert = q > threshold
    scores = p[:, 1:] if attack_subtype_scores is None else np.asarray(attack_subtype_scores, dtype=np.float64)
    if scores.shape != p[:, 1:].shape or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Matching finite nonnegative subtype scores required')
    subtype = 1 + scores.argmax(1)
    return {
        'attack_score': q,
        'attack_alert': alert,
        'subtype': subtype,
        'predicted': np.where(alert, subtype, 0),
        'threshold': threshold,
    }
