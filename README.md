# FedCAID

FedCAID is a reproducible benchmark for local and federated intrusion detection
on vehicle CAN and network flow data. The main experiment compares local and cross-client attack subtype forests on identical
alarms from a personalized dual head TabM. The historical
benchmark measures compact class score updates and shared subtype classifiers.

[![FedCAID checks](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml/badge.svg)](https://github.com/wudidewe/fed-caid/actions/workflows/revision.yml)

## Cite the software

The following version archives identify the historical experiments they reproduce.

| Evaluation | Source commit | Version DOI |
| --- | --- | --- |
| Original development benchmark | [29fc027](https://github.com/wudidewe/fed-caid/tree/29fc027963374bb05b9d3f783ad942e59bd8323d) | [10.5281/zenodo.24857754](https://doi.org/10.5281/zenodo.24857754) |
| Reserved TEST and public validation | [72b88e2](https://github.com/wudidewe/fed-caid/tree/72b88e2a2d90c2ebcfffc9535be3d63402357b86) | [10.5281/zenodo.24857830](https://doi.org/10.5281/zenodo.24857830) |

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

### Reproduce the historical review benchmark

Run `python main.py --full-review` for the experiment reported in the original
development benchmark. Its output is under `outputs/fedcaid_review/`. It trains
the dual head attention TabM on all grouped
TRAIN rows for each of the four datasets and seeds 42 through 46. Each client
uses the benign CAL holdout scores to fit and lock one scalar alarm threshold.
The detector, local adapter and compact federated adapter use that same alarm
mask when compared on grouped development validation (VAL). The adapters
can change predicted attack subtypes. The fixed 0.70 cutoff uses the same detector
scores and provides a threshold comparison. Find these results and paired
estimates under `alarm_comparison/`.

`benchmark_matrix/` records the separately trained original TabM and its full
weight FedAvg reference on the matched partitions. The CAN quantization, compact
adapter transfer, and later day CIC-UNSW-NB15 protocols are separate studies of
the original method. The Hulk and Exploits experiments compare subtype methods
under fixed binary alarms. Use `python main.py --class-cal-diagnostics` to run
the focused class conditioned CAL comparison with its scalar fallback.

The published development benchmark corresponds to the
[benchmark source commit](https://github.com/wudidewe/fed-caid/tree/29fc027963374bb05b9d3f783ad942e59bd8323d)
and the complete local run
`run_20261122_075325_718eo9nm` on 22 November 2026. The run plan records the
source file hashes. It used Windows, Python 3.11.13, PyTorch 2.5.1 with CUDA
12.1 and an NVIDIA GeForce RTX 4060 Laptop GPU. Earlier results can be traced
to their own run plans and source commits. See [the review evidence guide](docs/review_evidence.md)
for the current report tables.

### Evaluate the historical detector on reserved TEST

With the four datasets in place, use the following command from the project root:

```sh
python main.py reserved-test
```

In PyCharm, run the same `main.py` with `reserved-test` in the program arguments.
This protocol rebuilds the dual head model with the published settings. For each
dataset and seed it checks the partitions, validation confusion matrices, metrics
and CAL thresholds against the bundled November reference before scoring TEST
with those fitted models. A failed replay stops the study and identifies the
failed check. The three branches share the binary alarm mask.

Each run creates a directory under `outputs/reserved_test/` containing
`metrics_summary.csv`, `paired_intervals.csv`, `per_class.csv` and
`decision_changes.csv`. Full TEST and unique unseen inputs are reported
separately. The source captures are shared with development, so this is a
retrospective holdout. Give `--out` the same directory to continue an interrupted
run with its original configuration. Run `python main.py reserved-test --help`
for the dataset and reference options. For a quick CPU check without the data,
use `python main.py reserved-test --smoke`.

### Inspect decision changes and class coverage

To audit saved cases during or after reserved TEST, run the command below.
Replace the source path with the existing run and choose a new report directory.
This command reads the saved predictions and requires no training or raw datasets.

```sh
python main.py review-evidence --source outputs/reserved_test/my_run --out outputs/review_evidence/my_snapshot
```

`evidence_status.json` gives the number of verified cases and identifies a
partial run. Each CSV includes the run status. `decision_transitions.csv`
counts corrected labels, newly incorrect labels and changes between two
incorrect labels. `subtype_change_cells.csv` identifies the true and predicted
classes involved. `class_support.csv` and `false_alarm_destinations.csv`
show which classes were represented and where benign records were sent.
The false alarm destination shares use all false alarms as the denominator.
FAR itself uses all benign records. Full TEST retains every record. The unique
view takes one representative per unseen input with a consistent label.

The same command can audit the completed five seed directory produced by
`temporal-dual`. For either protocol, `paired_intervals.csv` gives differences
in percentage points for local adaptation versus the detector, federated versus
local adaptation and federated adaptation versus the detector. The interval is
computed across matched seeds on the same records. `per_class.csv` gives the
individual class results. In `support_tier_summary.csv`, each supported attack
class contributes equally to class mean recall, while row weighted recall gives
each labelled attack record equal weight. A class absent from a partition has
undefined recall.

### Measure subtype score margins on validation

This separate, optional diagnostic **refits** the frozen benchmark configuration
on TRAIN and CAL to recover attack class probabilities. The saved TEST decision
files contain only a binary alarm probability and predicted labels. Start this
study explicitly with a separate output directory:

```sh
python main.py score-margins --device cuda --out outputs/score_margins/my_run
```

The default covers four datasets and seeds 42 through 46. Run the same command
to continue an interrupted margin study. Each case must reproduce its archived
grouped VAL result and fixed predictions before statistics are written.
`score_margins.csv` gives three paired comparisons per client for all alarms
and for alarms on true attacks. The score gap compares the two leading attack
classes on the starting branch, in log score units using the adapter's input
floor. A gap above the fitted bound (plus numerical tolerance) guarantees that
the fitted vector change cannot reverse the winner. Rows below the bound can
still retain their labels. The CSV also gives the observed changes and the
number of eligible alarms. TEST is not scored by this command.

The replay also writes `cal_fit_saturation.csv` with separate denominators for
benign records, attack records and all CAL fitting records. To recover measured
clipping, encoding and gradients from a completed primary benchmark without
refitting, use the original local run with its private round logs:

```sh
python main.py score-margins --archive-rounds outputs/fedcaid_review/my_run --out outputs/score_margins/archived_rounds
```

### Rebuild the local controls in Table B4

From a completed benchmark run, export scores, logical payloads and paired
differences for the original single output TabM on grouped VAL:

```sh
python main.py export-table-b4 --source outputs/fedcaid_review/my_run --out outputs/table_b4/my_snapshot
```

The detector with scalar CAL and its local adapter both exchange zero update
bytes. The export checks both against the compact exchange and full weight
FedAvg on the same evaluation population and seeds. FedAvg also changes
preprocessing and client weighting. Use the federated versus local adapter
contrast to assess the added exchange step.

### Evaluate the historical compact adapter on a later NB15 day

For the CIC-UNSW-NB15 chronological experiment, run the root `main.py` in
PyCharm with **Program arguments** set to `temporal-dual`. From a terminal:

```sh
python main.py temporal-dual
```

Use the original NB15 flow CSV in the normal project dataset layout. The study
uses seeds 42 through 46, the historical dual head TabM and one scalar CAL threshold
per client. It reuses the archived time windows: 22 January 2015 for TRAIN,
17 February for CAL and VAL in successive windows, and 18 February for TEST.
The splitter removes exact inputs already seen in earlier roles. TRAIN fits the
detectors. Earlier CAL fits the adapters and locks the alarm thresholds.
The fitting function receives an empty TEST partition. Before scoring the
later day, each seed verifies development decisions and records the fitted
state and thresholds. The three primary branches share the binary alarms.

The default output is `outputs/nb15_dual_temporal/`. Repeating the same command
checks the receipts and continues after completed seeds. An interrupted seed
restarts from its original configuration. Use `--out` for a
separate run. After five seeds, `metrics_summary.csv` gives means by method
and role, `paired_intervals.csv` compares federated and local adaptation,
and `per_class.csv` gives class support, precision and recall. Read full TEST
and unique unseen inputs separately.

`temporal_reference_summary.csv` compares each dual head configuration with
its archived single output counterpart in percentage points. The software checks
the ordered source partitions, class support, client routing and the original
row selection code. The two configurations use different detectors and CAL
settings, so their difference measures the configurations as a whole. These
dates come from the same benchmark collection. The historical numbers stored
with the software are aggregate reference values; new measurements appear
only after running the dual head study.

## Optional CSE-CIC-IDS2018 replay

Place the unmodified capture at `dataset/CSE-CIC-IDS2018/02-16-2018.csv`
using the [dataset guide](dataset/README.md#optional-cse-cic-ids2018-capture).
Running `python main.py --full-review` then scores this capture using the five
frozen Hulk models from that historical workflow.
Read `hulk_2018/SUMMARY.md` and `hulk_2018/diagnostics/SUMMARY.md` inside
the run directory. Without the optional CSV, the command completes the
ordinary four dataset workflow.

To replay the capture without retraining, keep the original CIC-IDS-2017
CSVs and select a completed full review directory that still contains its
verified `hulk_attribution/` models:

```sh
python main.py --hulk-2018 <completed-full-run>
```

Use `--hulk-2018-source <path-to-original-csv>` to specify the capture in
another location for either command. Focused replay writes a new directory
under `outputs/hulk_2018_review/` and leaves the selected run intact. Use
focused replay to retry an interrupted 2018 step after its primary workflow
has completed.

This is an exploratory evaluation of one published capture. The score
diagnosis compares the frozen working point with a threshold replay fitted
on 2017 CAL. The low FAR curve calculated from the 2018 labels describes
performance on that capture. Results are kept separate from the primary
benchmark and the predeclared independent confirmation.

## Reviewer tests and installation checks

The focused tests exercise group isolation, fresh dual head training, VAL selection, the fixed alarm comparison, the local CatBoost control and paired intervals on small fixtures. Run them from the checkout with the first command. The second command runs the complete test suite.

```sh
python -m unittest discover -s tests -p test_reviewer_primary.py -v
python -m unittest discover -s tests -v
python main.py --demo
python main.py --smoke
```

`--demo` runs a small synthetic CPU example and saves a receipt in
`outputs/fedcaid_demo/`. `--smoke` exercises the synthetic integration suite.
Both print `synthetic_only=True`. These checks require Python dependencies and
run without the source CSVs. The current unit tests are in [tests/](tests/).
The [historical test suite](https://github.com/wudidewe/fed-caid/tree/29fc027963374bb05b9d3f783ad942e59bd8323d/tests)
records the 364 tests that accompanied the original benchmark.

The aggregation log reports the round and encoding scale when the decoded mean
is exactly zero. A zero mean can also arise when nonzero client updates cancel.

## Historical review results and follow up

Start with `outputs/fedcaid_review/run_*/report/SUMMARY.md`.

| File | Contents |
| --- | --- |
| `final_plan.json` | Source and entry point hashes, input checks and planned stages |
| `final_complete.json` | Stage status, including failures and pending evidence |
| `report/SUMMARY.md` | Experiment coverage, metrics and paired results |
| `report/tables/` | Per stage working points, class support and confusion counts |

Predeclared independent Hulk confirmation and LAN measurements require separate
local JSON files. Create `external/` when supplying a declaration there, or
pass its path with `--hulk-manifest` or `--lan-manifest`. Without those files the local
run can finish with status `completed_with_pending`. The command returns exit
code 2 for failures or pending required stages. See the
[independent capture guide](docs/external_preflight.md) and the
[LAN setup guide](docs/protocol_validation.md).

Use `python main.py --refresh-report <run-directory>` to rebuild a report from a
completed run in a separate directory. The new report records the status of its
source run. `python main.py --help` lists focused experiments and resume options.
Resume requires a compatible source snapshot.

The default NB15 low FAR study preserves the candidate random streams used for
the manuscript. To run a separate comparison with one candidate stream per
seed and client, use `python main.py --nb15-low-far --independent-client-rng`.
The run plan records which setting was used.

See [validation and reproduction](docs/review_readiness.md) for the evaluation
scope and [software comparison](docs/software_comparison.md) for related packages.

## License

The [Apache License 2.0](LICENSE) covers the FedCAID source. Third party notices
are under [src/vendor](src/vendor). Dataset providers' terms apply to their data.
