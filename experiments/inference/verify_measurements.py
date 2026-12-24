"""Recompute the summary from the recorded calls without loading data or fitted models."""
import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def verify(root):
    summary = read(root / "summary.csv")
    expected = {"Car-Hacking", "CIC-IDS-2017", "CIC-IoV-2024", "CIC-UNSW-NB15"}
    if len(summary) != 4 or {row["dataset"] for row in summary} != expected:
        raise ValueError("Expected one summary row for each of the four datasets")
    for row in summary:
        dataset = row["dataset"]
        calls = read(root / f"{dataset}_calls.csv")
        agreement = read(root / f"{dataset}_agreement.csv")
        protocol = dict(seed=42, receivers=3, timed_positions=768, warm_positions=96, passes=6,
                        serial_calls=4608, batch_calls=18)
        if any(int(row[key]) != value for key, value in protocol.items()):
            raise ValueError(f"{dataset}: inconsistent timing protocol")
        comparisons = {(int(r["receiver"]), int(r["trial"]), r["mode"]) for r in agreement}
        expected_comparisons = {(c, t, mode) for c in range(3) for t in range(1, 7) for mode in ("serial", "batch")}
        if len(agreement) != 36 or comparisons != expected_comparisons:
            raise ValueError(f"{dataset}: expected one comparison per receiver, pass and input size")
        for field in ("alarm_mismatches", "label_mismatches"):
            if int(row[field]) or any(int(r[field]) for r in agreement):
                raise ValueError(f"{dataset}: reference comparison failed ({field})")

        single = [r for r in calls if r["mode"] == "serial"]
        batch = [r for r in calls if r["mode"] == "batch"]
        if len(single) != 4608 or len(batch) != 18 or len(calls) != len(single) + len(batch):
            raise ValueError(f"{dataset}: incomplete timed calls")
        n = sum(int(r["rows"]) for r in single)
        if n != 4608 or n != sum(int(r["rows"]) for r in batch):
            raise ValueError(f"{dataset}: different numbers of timed records")
        for records in (single, batch):
            for trial in range(1, 7):
                alarms = sum(int(r["alarms"]) for r in records if int(r["trial"]) == trial)
                if alarms != int(row["reference_alarms"]):
                    raise ValueError(f"{dataset}: alarm count differs on pass {trial}")
        one = [int(r["elapsed_ns"]) for r in single]
        many = [int(r["elapsed_ns"]) for r in batch]
        values = dict(serial_median_ms=median(one) / 1e6, serial_p95_ms=percentile(one, .95) / 1e6,
                      batch_median_ms=median(many) / 1e6, serial_rows_s=n * 1e9 / sum(one),
                      batch_rows_s=n * 1e9 / sum(many), throughput_ratio=sum(one) / sum(many))
        for field, value in values.items():
            if not isclose(value, float(row[field]), rel_tol=1e-10):
                raise ValueError(f"{dataset}: recorded calls disagree with summary ({field})")
        print(f"{dataset}: verified {len(calls)} timings and {len(agreement)} reference comparisons.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path(__file__).parent / "results")
    verify(parser.parse_args().results)
