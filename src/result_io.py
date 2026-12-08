"""Tabular and JSON outputs shared by training and reporting."""

import csv
import json
from pathlib import Path

import numpy as np


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
    if not fields:
        rows = list(rows)
        fields = list(dict.fromkeys(field for row in rows for field in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def divide(num, den):
    """Return elementwise num divided by den, with zero wherever den is nonpositive."""
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
