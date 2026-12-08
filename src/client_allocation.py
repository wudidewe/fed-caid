"""Allocate client training partitions and route held out observations."""

import numpy as np

from .calibration_split import InfeasibleDesign

def allocate_clients(parts, classes, clients, alpha, seed):
    """Simulate label-skew development clients and route TEST without its labels."""
    rate_rng, *role_rngs = np.random.SeedSequence(seed).spawn(len(parts) + 1)
    rates = np.random.default_rng(rate_rng).dirichlet(np.full(clients, alpha), size=classes)
    result = [{} for _ in range(clients)]
    repairs = {}
    for (role, (_, labels)), role_seed in zip(parts.items(), role_rngs):
        rng = np.random.default_rng(role_seed)
        if role == 'test':
            for client, indices in zip(result, np.array_split(rng.permutation(len(labels)), clients)):
                client[role] = indices
            repairs[role] = 0
            continue
        bags = [[] for _ in range(clients)]
        for label in range(classes):
            indices = rng.permutation(np.flatnonzero(labels == label))
            cuts = np.cumsum(rng.multinomial(len(indices), rates[label]))[:-1]
            for bag, indices in zip(bags, np.split(indices, cuts)):
                bag.append(indices)
        rows = [rng.permutation(np.concatenate(bag)) for bag in bags]
        minimum = 2 if role in ('train', 'cal') else int(len(labels) >= clients)
        if len(labels) < minimum * clients:
            raise InfeasibleDesign(f'{role.upper()} has too few rows for {clients} clients')
        moves = 0
        for i, indices in enumerate(rows):
            while len(indices) < minimum:
                donor = max(range(clients), key=lambda index: len(rows[index]))
                if len(rows[donor]) <= minimum:
                    raise RuntimeError(f'Cannot balance the minimum {role.upper()} support')
                indices = np.append(indices, rows[donor][-1])
                rows[donor] = rows[donor][:-1]
                moves += 1
            rows[i] = indices
        if sum(map(len, rows)) != len(labels):
            raise RuntimeError(f'Invalid {role.upper()} client allocation')
        for client, indices in zip(result, rows):
            client[role] = indices
        repairs[role] = moves
    return result, repairs
