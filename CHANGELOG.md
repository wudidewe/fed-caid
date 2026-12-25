# Changelog

## Integrated result export (1.0.0)

The default command now runs the 21 cases, saves the numeric results and draws
Figures 2 to 5 from the same experiment. It exports PDF, SVG and 1200 dpi RGB PNG
files. The synthetic CPU example also exports its own plot. The separate check
of archived timing records produces no figures. The release includes all
18,504 measured call times from the full run and 144 checks of the alarm
and class predictions used for Figure 5 and Table S14.

## Paper reproduction tools (1.0.0)

The source release includes CPU inference sampling and timing, published call
records and the scripts for Figures 2 through 5. A single command runs the
four dataset benchmark, builds the figures and measures inference on the host.

## Shared forest benchmark (1.0.0)

The default experiment trains a personalized dual head TabM and local attack
subtype forests on four datasets. It compares local and shared forests on the
same binary alarms. Each grouped evaluation runs seeds 42 through 46. A separate
single seed evaluation tests the model on a later day of CIC-UNSW-NB15.

The reports include class support, paired seed differences, receiver error rates,
and the costs of preparing shared features, training the detector and distributing
forests. The result checker recalculates the metrics from the saved outputs.

The Python distribution is named `fedcaid`. The source and wheel use the same
experiment package. The repository includes a synthetic CPU example and tests
for the current workflow. Experiment-specific code and tests for earlier
benchmarks remain available in the following snapshots.

| Historical benchmark | Source | Archived version |
| --- | --- | --- |
| Compact class adapters and shared subtype classifiers | [29fc027](https://github.com/wudidewe/fed-caid/tree/29fc027963374bb05b9d3f783ad942e59bd8323d) | [Zenodo](https://doi.org/10.5281/zenodo.24857754) |
| Reserved TEST, decision changes and later day evaluation | [72b88e2](https://github.com/wudidewe/fed-caid/tree/72b88e2a2d90c2ebcfffc9535be3d63402357b86) | [Zenodo](https://doi.org/10.5281/zenodo.24857830) |
