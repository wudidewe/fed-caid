# FedCAID

FedCAID is a reproducible benchmark for local and federated intrusion detection
on vehicle CAN and network flow data. The main experiment compares local and cross-client attack subtype forests on identical
alarms from a personalized dual head TabM. The earlier compact adapter studies are available in the version archives below.

[![FedCAID checks](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml/badge.svg)](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml)

## Cite the software

Each archive preserves the source commit used for the corresponding experiment.

| Evaluation | Source commit | Version DOI |
| --- | --- | --- |
| Shared forest benchmark | [00f4446](https://github.com/wudidewe/fed-caid/tree/00f444620ae3d95648969db25a324782735258fe) | [10.5281/zenodo.24972575](https://doi.org/10.5281/zenodo.24972575) |
| Original development benchmark | [29fc027](https://github.com/wudidewe/fed-caid/tree/29fc027963374bb05b9d3f783ad942e59bd8323d) | [10.5281/zenodo.24857754](https://doi.org/10.5281/zenodo.24857754) |
| Reserved TEST and public validation | [72b88e2](https://github.com/wudidewe/fed-caid/tree/72b88e2a2d90c2ebcfffc9535be3d63402357b86) | [10.5281/zenodo.24857830](https://doi.org/10.5281/zenodo.24857830) |

## Reproduce the paper and supplement

Download the source with measurement and plotting tools from the [GitHub release](https://github.com/wudidewe/fed-caid/releases/tag/forest-reproduction-20261209.2), the [Gitee source mirror](https://gitee.com/liuluz/fed-caid/tree/forest-reproduction-20261209.2) or the [Zenodo version series](https://doi.org/10.5281/zenodo.24857752). Use Python 3.11 and place the 19 provider CSV files at the paths in the [dataset guide](dataset/README.md). From the extracted directory run:

```sh
python -m pip install -r requirements.txt
python main.py --all-experiments --out outputs/paper
```

Use a new output directory. This command fits the 20 grouped cases and the later day case, evaluates their controls, draws Figures 2 through 4, and measures single record and batch inference for Figure 5 and Table S14. It uses each dataset's grouped seed 42 models for inference on one CPU thread.

| Paper or supplement item | Where to find the output under `outputs/paper/` |
| --- | --- |
| Detection, class support, paired differences and receiver error rates | `report/`, with split audits and confusion counts in the case directories |
| Figures 2, 3 and 4, communication and runtime (S6), CAN confusion counts (S11 and S12), and reference contrasts (S13) | `figures/`, including plotting values and CSV tables |
| Figure 5 and Table S14 | `figures/` for the figure, `inference/results/` for individual calls, prediction agreement, environment and summary |

To time an existing complete run on another host, keep its fitted models and the provider files and run `python main.py --inference-from outputs/paper --out outputs/timing`. To check the **published** CPU measurements without training or downloading data, run `python main.py --verify-inference --out outputs/published_figure`. This recalculates the summary from the distributed timing records and redraws Figure 5. New measurements report the elapsed time on the machine used.

Figure 1 describes the software workflow. The [earlier studies](#earlier-studies) have separate source snapshots for the historical comparisons cited in the text and supplement.

## Run the primary experiment

1. Open the project root in PyCharm and select a Python 3.11 interpreter. Install [requirements.txt](requirements.txt) in that interpreter.
2. Place the four original datasets under `dataset/` following the [dataset preparation guide](dataset/README.md).
3. Run the root [main.py](main.py) with the program arguments empty. The console prints the output directory and the current case.

From a terminal in the repository root, run the following commands.

```sh
python -m pip install -r requirements.txt
python main.py
```

The runner trains 21 cases from the source data. It starts new detector weights, fits new forests and calculates the calibration thresholds and prior exponents for every case.

| Dataset | Protocol | Seeds |
| --- | --- | --- |
| CIC-IoV-2024, Car-Hacking, CIC-IDS-2017, CIC-UNSW-NB15 | Grouped by exact input | 42 to 46 |
| CIC-UNSW-NB15 | Later day from the same collection | 42 |

To choose a device and output directory, run `python main.py fresh-forest --device cuda --out outputs/fresh_forest/my_run`. Use a new directory for each run. With no device argument, the runner uses CUDA when available and CPU otherwise. An installed wheel provides the same workflow through `python -m experiments.fresh_forest.run` from a directory containing `dataset/`.

### Training and evaluation

- **TRAIN.** Each dataset uses three clients and a Dirichlet concentration of 0.8 for label allocation. The dual head TabM has eight ensemble members. FedAvg uses three rounds of 2, 2 and 1 local epochs, followed by two epochs of local fine tuning. Each client also fits 128 unweighted Extra Trees on its own attack observations in common feature coordinates.
- **CAL.** The scalar alarm rule uses benign observations from the calibration holdout, a nominal FAR target of 1% and a threshold floor of 0.5. The main alarm applies the global model cutoff to the personalized detector. A client with insufficient benign calibration support uses the global detector with a fallback cutoff. The observed TEST FAR is reported for each receiver.
- **VAL.** The shared subtype classifier averages the available client forests' class probabilities on alarmed records. It adjusts these scores using attack class frequencies from TRAIN. Each receiver selects its exponent from 0 to 0.30 in steps of 0.05 on uniformly routed VAL, maximizing macro F1 over supported classes. Ties select the smallest exponent.
- **TEST.** The primary route assigns observations to clients without reading their labels. A second allocation uses labels to assess sensitivity to receiver composition. Both score the same locked models on the full TEST partition and on distinct unseen inputs. Grouped partitions retain repeated records within each role and isolate exact feature vectors across roles.

The matched local forest comparison holds the binary alarm, receiver, class prior and exponent fixed. It measures the effect of sharing forests. Additional controls include a locally tuned forest on those alarms, a fully private TabM and forest with zero communication, the third round full weight FedAvg model, and independent local CatBoost classifiers.

The primary workflow runs on one host. Its shared preprocessing step pools a sample of TRAIN features. Clients exchange model parameters, pooled attack counts and fitted forests in the simulation. The reported logical bytes separate preprocessing, training and forest delivery. The historical compact adapter protocol has its own two collector trust assumptions.

### Results

The default output is a new directory under `outputs/fresh_forest/`. The top level `progress.json` records completed cases. Each case has its own `run.log`, calibration and selection records, fitted models, and evaluation results.

| File | What it contains |
| --- | --- |
| `report/SUMMARY.md` | Accuracy, macro F1, weighted F1, FAR and FNR, with the matched forest comparison |
| `report/metrics_by_seed.csv` and `report/per_class_by_seed.csv` | Seed results, class support, precision, recall and F1 |
| `report/paired_by_seed.csv` and `report/paired_intervals.csv` | Within-seed contrasts and 95% paired Student t intervals |
| `report/client_rates_by_seed.csv` | Receiver FAR and FNR with their denominators |
| Each case's `communication.csv` and `complete.json` | Training exchange, forest and count payloads, test population and timing |

The primary macro F1 uses every class present in the evaluation view. The support sensitivity uses classes with at least 30 true observations. Grouped summaries span seeds 42 to 46 and also show seeds 43 to 46 separately. These seeds vary training and routing on the same held-out traffic. The single chronological case gives a point estimate.

After completion, audit the TEST results and seed coverage with `python tools/verify_primary_results.py outputs/fresh_forest/my_run`, replacing the example path with the run directory printed by the program. Add `--reference outputs/fresh_forest/previous_run` to compare numerical results with an earlier full run.

See the [software comparison](docs/software_comparison.md) for the scope of related tools.

## Installation and tests

Python 3.11 is the version used for the recorded experiments. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python main.py --demo
```

The tests cover exact input grouping, chronological splits, threshold calibration, subtype voting and the paired comparisons. The CPU example trains all three clients on generated records, fits the forests and local CatBoost controls, and writes both TEST routes and a summary under `outputs/fedcaid_demo/`. The example works without the provider CSVs.

GitHub Actions runs the tests on Ubuntu and Windows and installs the wheel into a separate environment. The wheel includes the vendored model code and all twelve dataset preparation files. From a working directory containing the documented `dataset/` layout, start the installed benchmark with `python -m experiments.fresh_forest.run`.

## Earlier studies

The supplementary notes to Tables S3 and S10 describe the compact adapter, shared linear head and earlier scale measurements. To run the archived workflows from this release, install their additional dependency and point the launcher at your provider data:

```sh
python -m pip install psutil==5.9.8
python tools/reproduce_archived.py all --data-dir dataset
```

Use `development`, `reserved-test` or `score-margins` in place of `all` to select one workflow. The development and reserved TEST runners use the pinned source versions in the archive table. The score margin diagnostic uses the source subset bundled from [commit 108f487](https://github.com/wudidewe/fed-caid/tree/108f487d8676505f619b4913525b692104392366). The [current dataset guide](dataset/README.md) lists the provider sources for all three workflows.

The historical launcher uses the Zenodo archives by default. To fetch the same
historical sources from the public Gitee mirror instead, append
`--repository https://gitee.com/liuluz/fed-caid.git`.

## License

The [Apache License 2.0](LICENSE) covers the FedCAID source. Third party notices are under [src/vendor](src/vendor). Dataset providers' terms apply to their data.
