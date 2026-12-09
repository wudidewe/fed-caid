"""Measure resident CPU inference on the same TEST records singly and in batches."""
import argparse
import csv
from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .frozen_predictor import FrozenPredictor

DATASETS = ("CIC-IoV-2024", "Car-Hacking", "CIC-IDS-2017", "CIC-UNSW-NB15")
REPEATS = 6


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def measure_one(dataset, cfg):
    print("Loading", dataset, flush=True)
    case = cfg.run / "grouped" / dataset / "seed42"
    predictor = FrozenPredictor(case)
    with np.load(cfg.inputs / (dataset + ".npz")) as f:
        x = [f[f"x{i}"] for i in range(3)]
        warm = [f[f"warm{i}"] for i in range(3)]
        idx = [f[f"idx{i}"] for i in range(3)]
    assert len(set(np.concatenate(idx))) == 768
    assert all(len(v) == 256 for v in x) and all(len(v) == 32 for v in warm)
    assert all(m is None or m.n_jobs == 1 for m in predictor.forests)
    singles = [[a[row:row+1] for row in range(len(a))] for a in x]
    # Exercise both input sizes before timing. The 32 warm positions per receiver are disjoint from TEST timing positions.
    for client in range(3):
        warm_batch = np.tile(warm[client], (8, 1))
        for _ in range(2):
            for row in range(len(warm[client])):
                predictor.predict(client, warm[client][row:row+1])
            predictor.predict(client, warm_batch)
    calls = []
    results = {}
    for trial in range(REPEATS):
        modes = ("serial", "batch") if trial % 2 == 0 else ("batch", "serial")
        for mode in modes:
            for k in range(3):
                c = (trial + k) % 3
                pieces = singles[c] if mode == "serial" else (x[c],)
                alarms = []
                labels = []
                for j, piece in enumerate(pieces):
                    t = time.perf_counter_ns()
                    a, y = predictor.predict(c, piece)
                    elapsed = time.perf_counter_ns() - t
                    alarms.append(a)
                    labels.append(y)
                    calls.append(dict(dataset=dataset, trial=trial+1, receiver=c, mode=mode,
                                      offset=j if mode=="serial" else 0, rows=len(piece),
                                      elapsed_ns=elapsed, alarms=int(a.sum())))
                results[trial, c, mode] = np.concatenate(alarms), np.concatenate(labels)
        print(f"  {dataset}, pass {trial+1}/{REPEATS} complete", flush=True)
    # Run the original evaluation implementation independently, outside both timing windows.
    checks = []
    total_alarms = 0
    for c in range(3):
        ref_a, ref_y = predictor.reference(c, x[c])
        total_alarms += int(ref_a.sum())
        for trial in range(REPEATS):
            for mode in ("serial", "batch"):
                a, y = results[trial, c, mode]
                checks.append(dict(dataset=dataset, receiver=c, trial=trial+1, mode=mode, rows=len(ref_y),
                                   reference_alarms=int(ref_a.sum()), alarm_mismatches=int(np.sum(a!=ref_a)),
                                   label_mismatches=int(np.sum(y!=ref_y))))
    serial = np.array([r["elapsed_ns"] for r in calls if r["mode"] == "serial"])
    batch = np.array([r["elapsed_ns"] for r in calls if r["mode"] == "batch"])
    n = 768
    serial_rate = n * REPEATS * 1e9 / serial.sum()
    batch_rate = n * REPEATS * 1e9 / batch.sum()
    summary = dict(dataset=dataset, seed=42, receivers=3, timed_positions=n, warm_positions=96, passes=REPEATS,
                   reference_alarms=total_alarms, serial_calls=len(serial), batch_calls=len(batch),
                   serial_median_ms=float(np.median(serial)/1e6), serial_p95_ms=float(np.quantile(serial,.95)/1e6),
                   batch_median_ms=float(np.median(batch)/1e6), serial_rows_s=serial_rate,
                   batch_rows_s=batch_rate, throughput_ratio=batch_rate/serial_rate,
                   alarm_mismatches=sum(r["alarm_mismatches"] for r in checks),
                   label_mismatches=sum(r["label_mismatches"] for r in checks))
    write_rows(cfg.out / (dataset + "_calls.csv"), calls)
    write_rows(cfg.out / (dataset + "_agreement.csv"), checks)
    print(summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "inputs", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    cfg = p.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = dict(start_utc=datetime.now(timezone.utc).isoformat(), cpu=cpu_name(), system=platform.platform(),
                python=platform.python_version(), software={n:version(n) for n in ("numpy","torch","scikit-learn","threadpoolctl")},
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(), forest_jobs=1,
                backend="CPU", batch_size=256, paired_passes=REPEATS, clock="perf_counter_ns", seed=42,
                timing="Resident model, decoded feature matrix in RAM to binary alarm and final subtype",
                exclusions=["model and input loading", "packet capture or CSV parsing", "receiver assignment",
                            "forming a batch or waiting for arrivals", "network transport", "reference validation", "CSV reporting"])
    output = cfg.out / "environment.json"
    output.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = []
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            summary.append(measure_one(dataset,cfg))
            write_rows(cfg.out / "summary.csv", summary)
            gc.collect()
    meta["finish_utc"] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
