"""FedAvg training batches, epoch allocation and detector inference."""

import math

import numpy as np
import torch

from . import utils as core
from .alarm_model import binary_alarm_losses

def _pooled_train_sample(train_parts, cap, seed):
    """Sample shared preprocessing rows by their positions in the pooled TRAIN."""
    offsets = np.cumsum([0, *(len(y) for _, y in train_parts)], dtype=np.int64)
    selected = np.random.default_rng(seed).choice(int(offsets[-1]), size=min(cap, int(offsets[-1])), replace=False)
    selected.sort()
    boundaries = np.searchsorted(selected, offsets)
    return np.concatenate(
        [x[selected[boundaries[i] : boundaries[i + 1]] - offsets[i]] for i, (x, _) in enumerate(train_parts)]
    )


def _epoch_schedule(epochs, rounds):
    if type(epochs) is not int or type(rounds) is not int or not 1 <= rounds <= epochs:
        raise ValueError('FedAvg requires 1 <= rounds <= detector epochs')
    epochs_per_round, remainder = divmod(epochs, rounds)
    return [epochs_per_round + int(i < remainder) for i in range(rounds)]


def _train_client(model, transform, train, prior, epochs, rng, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.detector_lr, weight_decay=args.detector_weight_decay)
    x, y = train
    prior_offset = torch.as_tensor(prior, dtype=torch.float32, device=device)
    model.train()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for _ in range(epochs):
        finite_monitor = core.TrainingFiniteMonitor(device, 'FedAvg detector')
        order = rng.permutation(len(y))
        for start in range(0, len(y), args.batch_size):
            rows = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.as_tensor(transform(x[rows]), device=device))
            labels = torch.as_tensor(y[rows], dtype=torch.long, device=device)
            losses = core.classification_losses(logits + prior_offset, labels)
            losses = losses + binary_alarm_losses(logits, labels)
            loss = losses.mean()
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            finite_monitor.observe(loss, gradient_norm)
            optimizer.step()
            total_loss += loss.detach().double() * len(rows)
            if (start // args.batch_size + 1) % 500 == 0:
                finite_monitor.check()
        finite_monitor.check()
    mean_loss = float(total_loss) / (epochs * len(y))
    if not math.isfinite(mean_loss):
        raise FloatingPointError('Nonfinite FedAvg detector objective')
    return mean_loss


def _predict(model, transform, x, classes, device, batch_size):
    if not len(x):
        return np.empty((0, classes), dtype=np.float64)
    result = np.empty((len(x), classes), dtype=np.float64)
    for start in range(0, len(x), batch_size):
        rows = slice(start, start + batch_size)
        log_p = core.log_prediction(model, transform(x[rows]), device, batch_size)
        result[rows] = core.probabilities(log_p)
    return result
