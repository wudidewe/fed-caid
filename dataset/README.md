# Dataset setup

Obtain the four datasets from the official providers below and place the 19 required CSVs in the listed directories. The GitHub repository and its source archives contain the software and preparation recipes. The repository excludes raw datasets and generated caches.

## Official sources and expected layout

| Dataset | Official source | Required files |
| --- | --- | --- |
| CIC-IoV-2024 | [UNB CIC](https://www.unb.ca/cic/datasets/iov-dataset-2024.html) | Six decimal CSVs |
| Car-Hacking | [HCRL](https://ocslab.hksecurity.net/Datasets/CAN-intrusion-dataset) | Four attack CSVs |
| CIC-IDS-2017 | [UNB CIC](https://www.unb.ca/cic/datasets/ids-2017.html) | Eight CSVs from `MachineLearningCSV` |
| CIC-UNSW-NB15 | [UNB CIC](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html) | CICFlowMeter representation with its `Label` column |

Extract the 19 required CSVs into these exact locations relative to the repository root:

```text
dataset/
  README.md
  CICIoV2024/
    decimal/
      decimal_benign.csv
      decimal_DoS.csv
      decimal_spoofing-GAS.csv
      decimal_spoofing-RPM.csv
      decimal_spoofing-SPEED.csv
      decimal_spoofing-STEERING_WHEEL.csv
  Car-Hacking Dataset/
    DoS_dataset.csv
    Fuzzy_dataset.csv
    gear_dataset.csv
    RPM_dataset.csv
  CIC-IDS-2017 Dataset/
    Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    Friday-WorkingHours-Morning.pcap_ISCX.csv
    Monday-WorkingHours.pcap_ISCX.csv
    Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    Tuesday-WorkingHours.pcap_ISCX.csv
    Wednesday-workingHours.pcap_ISCX.csv
  CIC-UNSW-NB15/
    CICFlowMeter_out.csv
```

The raw directories can point to an existing data volume through a symbolic link or a Windows directory junction. Individual CSV files can also be linked. FedCAID reads each source under its documented name and verifies its byte count and SHA256 digest against `src/fedcaid_resources/preparation/<dataset>/recipe.json`. File matching is case insensitive. Editing CSV headers, encodings or line endings changes the digest. Caches and results are written separately under `data_cache/` and `outputs/`.

NB15 `CICFlowMeter.csv` is accepted as an alternative filename only when its bytes match the recorded `CICFlowMeter_out.csv` source. Original UNSW-NB15 tables and separate `Data.csv`/`Label.csv` are not interchangeable with this source. IoV binary/hexadecimal files, Car-Hacking `normal_run_data/` and other accompanying files are not required by the experiment.

After installing the dependencies, open the repository root in PyCharm and run `main.py` with no arguments. From a terminal in the repository root, use the following command to run the full forest benchmark.

```text
python main.py
```

The primary workflow verifies the raw CSVs and reconstructs the grouped partitions and the later day NB15 case from the published recipes. Results and figures are written to a new directory under `outputs/fresh_forest/`. To use a separate data location, pass `--data-project` with the parent of the `dataset/` directory. See the [project README](../README.md) for the output tables.

Keep the 12 recipe and row identity files under `src/fedcaid_resources/preparation/` unchanged. Generated caches belong under `data_cache/`, and results under `outputs/`. Follow each provider's terms for dataset use and redistribution.

The compact adapter and CSE-CIC-IDS2018 experiments have separate inputs and entry points in the [historical dataset guide](https://github.com/wudidewe/fed-caid/blob/108f487d8676505f619b4913525b692104392366/dataset/README.md).
