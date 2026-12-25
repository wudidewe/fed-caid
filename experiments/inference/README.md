# FedCAID CPU inference measurements

This supplement measures time from a decoded feature row in memory to the binary alarm and final class. Model loading, file I/O, receiver assignment, network transfers and the time spent waiting to fill a batch are outside the timed region.

The measurements for Figure 5 and Table S14 were recorded on 24 December 2026 (UTC) on Windows 11 (build 26300) with an AMD Ryzen 7 7435H CPU. To verify the supplied table using only Python's standard library, run `python -m experiments.inference.verify_measurements` from the repository root. Rerunning the timing experiment will give different durations as host conditions change.

## Reproduce the results

Prepare the four datasets following the repository's dataset guide. From the source root, run:

```console
python main.py --out outputs/full
```

This trains all 21 cases, draws the benchmark figures, reconstructs the seed 42 timing inputs, measures each dataset and checks the predictions against the benchmark evaluator. Figures are under `outputs/full/figures`. Per call measurements are in `outputs/full/inference/results`.

To measure inference alone with an existing completed run, use a fresh output directory:

```console
python main.py --inference-from outputs/full --out outputs/timing
```

With CSVs in a different checkout, append `--data-project PATH_TO_DIRECTORY_CONTAINING_DATASET`. The models come from your own benchmark run. The preparation step rebuilds the provider based grouped TEST rows and receiver assignment and matches them to each case audit. Sample arrays stay in your output directory. The published sampling manifests contain class counts and hashes.

To verify the archived numbers without datasets or models, run the following command.
It checks the call records only. Figure 5 is drawn after a new CPU measurement.

```console
python main.py --verify-inference
```

## Measurements

Each receiver contributes 256 measured records and 32 separate warmup records. The two input sizes share the same measured rows. Before timing each receiver, the script makes two warmup passes of 32 individual calls and one call on those 32 rows tiled to a batch of 256 per pass. Models are resident on a CPU. PyTorch, supported numerical libraries and each fitted forest use one computational thread.

Six paired passes alternate which input size is timed first. The first receiver rotates across passes. In each pass the 768 records for a dataset are processed as 768 individual calls and as three batches of 256, one per receiver. Each call includes the fitted feature transformation and TabM, the receiver cutoff and any forest voting and prior adjustment triggered by an alarm. Call times come from the system performance counter. Allocation of the input slices, extraction of the timing statistics and output validation are outside the timed calls.

The serial latency percentiles pool all 4,608 single calls for a dataset. Throughput divides total processed rows by the sum of timed durations for that input size, using 18 calls for the batch estimate. The throughput ratio divides batch throughput by serial throughput. The alarm count covers the 768 measured positions once each. The six repetitions describe timing on this machine. They reuse the same fitted seed and positions.

The reference path invokes the CPU scoring functions from the benchmark on the same records. For each mode and pass, the script compares the binary alarms and final labels by receiver. Agreement is assessed on the sampled positions.

## Recorded files

* `results/summary.csv` contains the results by dataset.
* `results/*_calls.csv` contains each timed call in chronological order within the dataset.
* `results/*_agreement.csv` gives agreement with the reference evaluator by pass, receiver and input size.
* `results/environment.json` records the timing environment.
* `manifests/` contains the sampled position and feature hashes, class counts and sampling specification.
