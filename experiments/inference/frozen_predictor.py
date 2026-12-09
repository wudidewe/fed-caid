"""Load a completed FedCAID case and predict with its resident shared forest workflow."""

from argparse import Namespace
import csv
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch


class FrozenPredictor:
    """Run a single published classification branch on already decoded feature rows."""

    def __init__(self, case: Path):
        from experiments.fresh_forest import heads
        from src import alarm_model, fedavg, personalization, utils

        self.case = Path(case)
        self.code = heads
        self.neural_predict = fedavg._predict
        self.decisions = utils.hierarchical_decisions
        self.personal = personalization.PERSONAL
        self.global_model = personalization.GLOBAL
        cfg = json.loads((self.case / 'case.json').read_text(encoding='utf-8'))['settings']
        self.args = Namespace(**{**cfg, 'device': 'cpu'})
        self.locks = json.loads((self.case / 'calibration.json').read_text(encoding='utf-8'))
        self.gammas = json.loads((self.case / 'gammas.json').read_text(encoding='utf-8'))['selected']
        with (self.case / 'class_counts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.clients = len(self.gammas['shared'])
        self.classes = 1 + max(int(r['class_id']) for r in rows)
        self.counts = np.zeros((self.clients, self.classes-1), dtype=np.int64)
        for r in rows:
            self.counts[int(r['client']), int(r['class_id'])-1] = int(r['train_support'])
        self.prior = heads._prior(self.counts.sum(axis=0))
        # Early checkpoints store BinaryAlarmTabM under its original module name.
        sys.modules.setdefault('src.revision_iov_binary', alarm_model)
        self.fitted = torch.load(self.case / 'networks.pt', map_location='cpu', weights_only=False)
        self.forests = self._read_forests('shared')
        self.reference_heads = None

    def _read_forests(self, kind):
        forests = []
        for client in range(self.clients):
            if self.counts[client].sum() == 0:
                forests.append(None)
            else:
                file = self.case / 'forests' / f'{kind}_client{client}.pkl'
                with file.open('rb') as stream:
                    forests.append(pickle.load(stream))
        return forests

    def _probabilities(self, family, client, raw):
        model, transform = self.fitted[family][client]
        return self.neural_predict(model, transform, raw, self.classes, 'cpu', self.args.batch_size)

    def predict(self, client, raw):
        """Return binary alarms and final labels. Input is a matrix, not standardized."""
        cold = self.locks['policy']['low_support'][client]
        if cold:
            family = self.global_model
            cutoff = self.locks['policy']['targeted_thresholds'][client]
        else:
            family = self.personal
            cutoff = self.locks['global'][client]
        probs = self._probabilities(family, client, raw)
        gate = self.decisions(probs, cutoff)
        active = gate['attack_alert']
        labels = gate['predicted'].astype(np.int16)
        if not active.any():
            return active, labels

        transformed = self.fitted[self.personal][client][1](raw[active])
        votes = np.zeros((len(transformed), self.classes-1), dtype=np.float64)
        senders = 0
        for forest in self.forests:
            vote = self.code._vote(forest, transformed, self.classes)
            if vote is not None:
                votes += vote
                senders += 1
        if senders:
            labels = self.code._labels(labels, active, votes / senders,
                                       self.prior, self.gammas['shared'][client])
        elif cold:
            # The original workflow uses the personalized subtype on a fallback global alarm.
            local = self._probabilities(self.personal, client, raw[active])
            labels[active] = 1 + local[:, 1:].argmax(axis=1)
        return active, labels

    def reference(self, client, raw):
        """Apply the published multi-branch evaluation on the same rows, outside timing."""
        if self.reference_heads is None:
            self.reference_heads = self.code.Heads(self.forests, self._read_forests('private'),
                                                   self.counts, [])
        active, _, bases, votes, _ = self.code._batch(
            raw, client, self.classes, self.fitted, self.locks, self.args, self.reference_heads)
        priors = self.code._priors(self.reference_heads, client)
        labels = self.code._labels(bases['shared'], active['shared'], votes['shared'],
                                   priors['shared'], self.gammas['shared'][client])
        return active['shared'], labels
