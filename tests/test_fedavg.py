"""Verify the training budget and sampling of common training coordinates."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src import personalization

from src.fedavg import _epoch_schedule, _pooled_train_sample


class FedAvgTests(unittest.TestCase):
    def test_train_only_sample_and_epoch_budget(self):
        x = np.arange(60).reshape(15, 4)
        train = [(x[:5], np.zeros(5)), (x[5:], np.zeros(10))]
        expected = np.sort(np.random.default_rng(29).choice(15, size=8, replace=False))
        np.testing.assert_array_equal(_pooled_train_sample(train, 8, 29), x[expected])
        self.assertEqual(_epoch_schedule(5, 3), [2, 2, 1])
        with self.assertRaisesRegex(ValueError, "rounds <= detector epochs"):
            _epoch_schedule(2, 3)

    def test_global_update_uses_train_row_counts_and_local_tuning_stays_separate(self):
        def model(*_):
            layer = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                layer.weight.zero_()
            return layer, np.asarray, 0

        def train_block(net, xy, prior, epochs, rng, args, receiver, block, family, history):
            with torch.no_grad():
                net.weight.add_(receiver + 1.)

        clients = [(np.zeros((n, 1), np.float32), np.arange(n) % 2) for n in (2, 4, 6)]
        args = SimpleNamespace(device='cpu', seed=42, prior_strength=.5, rounds=1, base_epochs=1)
        with patch.object(personalization, '_model', side_effect=model), \
             patch.object(personalization, '_fit_block', side_effect=train_block):
            fitted, _, costs = personalization._train(clients, 2, args)
        global_mean = (2 * 1 + 4 * 2 + 6 * 3) / 12
        np.testing.assert_allclose([m.weight.item() for m, _ in fitted[personalization.GLOBAL]],
                                   [global_mean] * 3)
        np.testing.assert_allclose([m.weight.item() for m, _ in fitted[personalization.PERSONAL]],
                                   np.arange(1, 4) + global_mean)
        cost = {row['mode']: row for row in costs}
        self.assertEqual(cost['local_private_7']['logical_model_bytes_schedule'], 0)
        self.assertEqual(cost[personalization.GLOBAL]['logical_model_bytes_per_round'], 2 * 3 * 4)
