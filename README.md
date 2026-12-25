# FedCAID

FedCAID is a reproducible benchmark for local and federated intrusion detection
on vehicle CAN and network flow data. The main experiment compares local and cross-client attack subtype forests on identical
alarms from a personalized dual head TabM. The earlier compact adapter studies are available in the version archives below.

[![FedCAID checks](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml/badge.svg)](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml)

## Quick start without datasets

Download the [current GitHub source](https://github.com/wudidewe/fed-caid/archive/refs/heads/master.zip)
or clone the repository. From the folder containing `main.py`, use a Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python main.py --demo
```

The CPU demo trains three clients on synthetic data and writes a report, a CSV table
and a sample plot to `outputs/fedcaid_demo/`. It uses the scores it just computed.
The full experiment below produces the four result figures in the paper.

## Run the full experiment

Place the 19 original CSV files for the four datasets as shown in the
[dataset guide](dataset/README.md). The repository contains the preparation recipes.
The raw datasets stay with their providers.

```sh
python main.py
```

Running `main.py` with no arguments checks all 19 files, trains the 20 grouped cases
and the single later day case from scratch, scores the controls and saves the tables.
It then draws Figures 2 to 4 and measures inference for Figure 5 and Table S14.
The timing step uses the four seed 42 models trained in this run on one CPU thread.
All four figures use this run's data. The console prints the new output directory
under `outputs/fresh_forest/` and the current case. In PyCharm, run the same file
from the project root with the program arguments empty.

The runner selects CUDA when available and CPU otherwise. To select a device explicitly,
use `--device cpu` or `--device cuda`. Training all 21 cases can take several hours.
If your data are in `D:/research/dataset/`, for example, use `--data-project D:/research`.

For a named run, choose a directory that does not yet exist.

```sh
python main.py --out outputs/paper
python tools/verify_primary_results.py outputs/paper
```

The earlier `python main.py --all-experiments` and `python main.py fresh-forest` commands
run the same pipeline. Run only one of these commands for a full experiment.

| Paper or supplement item | Output relative to the run directory |
| --- | --- |
| Detection, class support, paired differences and receiver error rates | `report/`, with split audits and confusion counts in the case directories |
| Figures 2, 3 and 4, communication and runtime (S6), CAN confusion counts (S11 and S12), and reference contrasts (S13) | `figures/`, including plotting values and CSV tables |
| Figure 5 and Table S14 | `figures/table_s14_inference.csv` and the plot, plus `inference/results/` for individual calls, prediction agreement, environment and summary |

### Figures and measurements

Every plot has a vector PDF with embedded fonts, an editable SVG and a white RGB PNG at
1200 dpi. Figure 1 is the workflow diagram. The results are plotted as the experiment runs.
The tables below are written to `figures/` before the corresponding plots are exported.

| Plot | Data generated in this run |
| --- | --- |
| Figure 2, macro F1 across five seeds | `benchmark_macro_f1.csv` |
| Figure 3, attack subtype precision and recall | `nb15_attack_subtypes.csv` |
| Figure 4, training time by stage | `training_time_by_seed.csv` and `training_time_summary.csv` |
| Figure 5, measured CPU latency and throughput | `table_s14_inference.csv` |

To repeat the timing measurement, keep the fitted models and provider files and run
`python main.py --inference-from outputs/paper`. If the inference directory already
exists, choose a new path with `--out outputs/timing`. See the
[timing protocol](experiments/inference/README.md) for the sample and measurement details.
The optional command `python main.py --verify-inference` checks the archived CPU
call records numerically. These records are never used to draw the experiment figures.

### Experiment design

| Dataset | Protocol | Seeds |
| --- | --- | --- |
| CIC-IoV-2024, Car-Hacking, CIC-IDS-2017, CIC-UNSW-NB15 | Grouped by exact input | 42 to 46 |
| CIC-UNSW-NB15 | Later day from the same collection | 42 |

### Training and evaluation

- **TRAIN.** Each dataset uses three clients and a Dirichlet concentration of 0.8 for label allocation. The dual head TabM has eight ensemble members. FedAvg uses three rounds of 2, 2 and 1 local epochs, followed by two epochs of local fine tuning. Each client also fits 128 unweighted Extra Trees on its own attack observations in common feature coordinates.
- **CAL.** The scalar alarm rule uses benign observations from the calibration holdout, a nominal FAR target of 1% and a threshold floor of 0.5. The main alarm applies the global model cutoff to the personalized detector. A client with insufficient benign calibration support uses the global detector with a fallback cutoff. The observed TEST FAR is reported for each receiver.
- **VAL.** The shared subtype classifier averages the available client forests' class probabilities on alarmed records. It adjusts these scores using attack class frequencies from TRAIN. Each receiver selects its exponent from 0 to 0.30 in steps of 0.05 on uniformly routed VAL, maximizing macro F1 over supported classes. Ties select the smallest exponent.
- **TEST.** The primary route assigns observations to clients without reading their labels. A second allocation uses labels to assess sensitivity to receiver composition. Both score the same locked models on the full TEST partition and on distinct unseen inputs. Grouped partitions retain repeated records within each role and isolate exact feature vectors across roles.

The matched local forest comparison holds the binary alarm, receiver, class prior and exponent fixed. It measures the effect of sharing forests. Additional controls include a locally tuned forest on those alarms, a fully private TabM and forest with zero communication, the third round full weight FedAvg model, and independent local CatBoost classifiers.

The primary workflow runs on one host. Its shared preprocessing step pools a sample of TRAIN features. Clients exchange model parameters, pooled attack counts and fitted forests in the simulation. The reported logical bytes separate preprocessing, training and forest delivery. The historical compact adapter protocol has its own two collector trust assumptions.

### Results

The top level `progress.json` reports completion after the final timing checks and figure exports.
Each case has its own `run.log`, calibration and selection records, fitted models and evaluation results.

| File | What it contains |
| --- | --- |
| `report/SUMMARY.md` | Accuracy, macro F1, weighted F1, FAR and FNR, with the matched forest comparison |
| `report/metrics_by_seed.csv` and `report/per_class_by_seed.csv` | Seed results, class support, precision, recall and F1 |
| `report/paired_by_seed.csv` and `report/paired_intervals.csv` | Within-seed contrasts and 95% paired Student t intervals |
| `report/client_rates_by_seed.csv` | Receiver FAR and FNR with their denominators |
| Each case's `communication.csv` and `complete.json` | Training exchange, forest and count payloads, test population and timing |

The primary macro F1 uses every class present in the evaluation view. The support sensitivity uses classes with at least 30 true observations. Grouped summaries span seeds 42 to 46 and also show seeds 43 to 46 separately. These seeds vary training and routing on the same held-out traffic. The single chronological case gives a point estimate.

The verification script recalculates the metrics and paired intervals and saves
`report/verification.json` and `report/formal_comparison.csv`. Add
`--reference outputs/fresh_forest/previous_run` to compare two runs. Timing depends on the
host and load. GPU CatBoost training can produce different predictions at a fixed seed.
Repeated inputs can amplify the effect of a changed prediction on the reported rates.

See the [software comparison](docs/software_comparison.md) for the scope of related tools.

## Tests

Python 3.11 is the version used for the recorded experiments. From the repository root:

```sh
python -m unittest discover -v
```

The tests cover exact input grouping, chronological splits, threshold calibration, subtype voting and the paired comparisons. The CPU example trains all three clients on generated records, fits the forests and local CatBoost controls, and writes both TEST routes and a summary under `outputs/fedcaid_demo/`. The example works without the provider CSVs.

GitHub Actions tests the CPU example, plot export and wheel installation on Ubuntu and Windows. The wheel includes the vendored model code, all twelve dataset preparation files and the plotting code. From a working directory containing the documented `dataset/` layout, start the installed benchmark with `python -m experiments.fresh_forest.run`.

## Reproduction release

The [GitHub release](https://github.com/wudidewe/fed-caid/releases/tag/forest-reproduction-20261225)
and [Gitee source](https://gitee.com/liuluz/fed-caid/tree/forest-reproduction-20261225)
use the tag `forest-reproduction-20261225` for FedCAID 1.0.0.
The GitHub release lists the DOI for this version. In the
[Zenodo version history](https://doi.org/10.5281/zenodo.24857752), select that tag
to obtain the matching source and timing records.

For a check without the provider datasets, run `python main.py --verify-inference`.
The archived calls in `experiments/inference/results/` were measured on 24 December
2026 (UTC) and correspond to Figure 5 and Table S14. Running `python main.py`
with the data measures the new models and plots those measurements.

## Optional historical workflows

The separate compact adapter and linear head studies use earlier source archives.
These are independent of the 21 cases above. To run them with your provider data:

```sh
python -m pip install psutil==5.9.8
python tools/reproduce_archived.py all --data-dir dataset
```

Use `development`, `reserved-test` or `score-margins` in place of `all` to select one workflow. The development and reserved TEST runners use pinned source versions from Zenodo. The score margin diagnostic uses the source subset bundled from [commit 108f487](https://github.com/wudidewe/fed-caid/tree/108f487d8676505f619b4913525b692104392366). The [current dataset guide](dataset/README.md) lists the provider sources for all three workflows.

The launcher retrieves the [development](https://doi.org/10.5281/zenodo.24857754) and
[reserved test](https://doi.org/10.5281/zenodo.24857830) sources from Zenodo.
Use `--archive-dir PATH` for local copies of the two source ZIP files.

## License

The [Apache License 2.0](LICENSE) covers the FedCAID source. Third party notices are under [src/vendor](src/vendor). Dataset providers' terms apply to their data.
