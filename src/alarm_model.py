"""TabM with a binary alarm and conditional attack subtype outputs."""

import torch
from torch.nn import functional

from . import utils as core

class BinaryAlarmTabM(core.CrossTabM):
    """Use one output projection for alarm and its other rows for attack subtype."""

    def forward(self, x):
        raw = super().forward(x)
        alarm, subtype = raw[..., :1], raw[..., 1:]
        return torch.cat((
            functional.logsigmoid(-alarm),
            functional.logsigmoid(alarm) + functional.log_softmax(subtype, dim=-1),
        ), dim=-1)


def make_binary_alarm_model(model, bins):
    """Keep the initialized attention backbone and partition its independent output rows."""
    if not isinstance(model, core.CrossTabM) or model.feature_attention is None:
        raise ValueError('The binary alarm model requires an attention CrossTabM backbone')
    binary = BinaryAlarmTabM(
        model.base,
        bins,
        ple_boundary_policy=model.ple_boundary_policy,
        feature_attention=True,
        can_id_training=model.can_id_values,
    )
    binary.load_state_dict(model.state_dict(), strict=True)
    return binary


def binary_alarm_logits(joint_logits):
    """Recover the raw alarm log odds from joint class log probabilities."""
    if joint_logits.ndim not in (2, 3) or joint_logits.shape[-1] < 2:
        raise ValueError('Joint logits must have batch/class or batch/member/class shape')
    return torch.logsumexp(joint_logits[..., 1:], dim=-1) - joint_logits[..., 0]


def binary_alarm_losses(joint_logits, labels):
    """Return auxiliary binary cross entropy averaged over ensemble members."""
    if labels.shape != (len(joint_logits),):
        raise ValueError('Binary alarm labels differ from the student batch')
    alarm = binary_alarm_logits(joint_logits)
    target = (labels > 0).to(dtype=alarm.dtype)
    if alarm.ndim == 2:
        target = target[:, None].expand_as(alarm)
    losses = functional.binary_cross_entropy_with_logits(alarm, target, reduction='none')
    if alarm.ndim == 2:
        losses = losses.mean(dim=1)
    return losses
