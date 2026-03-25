# CHB-MIT EEG Seizure Detection

PyTorch pipeline for patient-specific seizure detection on the CHB-MIT Scalp EEG Database. The project trains a dual-branch 1D CNN on 2-second EEG windows, evaluates segment-level and event-level performance, and can generate basic interpretability and whole-file timeline plots.

## Highlights

- Memory-aware training pipeline with chunked EDF reads for large recordings.
- Subject-specific seizure-based cross-validation.
- Segment-level and event-level evaluation metrics.
- Optional post-hoc analysis plots for individual windows and full EDF files.
- Command-line configuration instead of editing constants in source files.

## Repository Layout

```text
.
├── main.py              # CLI entry point
├── data_processing.py   # Compatibility import shim
├── data_processing_core.py  # EDF loading and window generation
├── dataset.py           # PyTorch Dataset wrapper
├── model.py             # 1D CNN model
├── engine.py            # Training, evaluation, event metrics
├── analysis.py          # Interpretability and timeline plots
└── requirements.txt     # Python dependencies
```

## Requirements

- Python 3.10+
- `pip`
- Enough disk space for the CHB-MIT dataset
- Optional: CUDA-enabled GPU for faster training

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Setup

The dataset is not included in this repository. The official source is the CHB-MIT Scalp EEG Database on PhysioNet:

- Dataset page: [https://physionet.org/content/chbmit/1.0.0/](https://physionet.org/content/chbmit/1.0.0/)
- DOI: [https://doi.org/10.13026/C2K01R](https://doi.org/10.13026/C2K01R)

PhysioNet reports the full uncompressed dataset size as about 42.6 GB. After download, the project expects this folder name in the repository root:

```text
chb-mit-scalp-eeg-database-1.0.0/
├── chb01/
├── chb02/
├── ...
├── chb24/
├── RECORDS
├── RECORDS-WITH-SEIZURES
└── SUBJECT-INFO
```

### Option 1: Download the full dataset

```bash
mkdir -p chb-mit-scalp-eeg-database-1.0.0
cd chb-mit-scalp-eeg-database-1.0.0
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/
cd ..
```

### Option 2: Download only the default demo subjects

The default example run uses `chb01` and `chb02`. If you only want a smaller test setup first:

```bash
mkdir -p chb-mit-scalp-eeg-database-1.0.0
cd chb-mit-scalp-eeg-database-1.0.0
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/chb01/
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/chb02/
cd ..
```

You can also download from the PhysioNet web interface or use the official AWS sync command shown on the dataset page, as long as the extracted directory structure matches the layout above.

## Usage

Run the default two-subject experiment:

```bash
python main.py
```

Run a single subject without the optional analysis plots:

```bash
python main.py --subjects chb01 --skip-analysis
```

Customize training:

```bash
python main.py \
  --data-dir /path/to/chb-mit-scalp-eeg-database-1.0.0 \
  --subjects chb01 chb02 chb03 \
  --epochs 20 \
  --batch-size 64 \
  --learning-rate 0.0005 \
  --post-process-l 3
```

## Outputs

- `trained_models/`: best fold model for each trained subject
- `analysis_results/`: interpretability plots and whole-file timelines

## Notes

- Training uses chunked EDF reads to avoid loading entire files into memory.
- Whole-file analysis loads a full EDF file for plotting, so it can still be memory intensive.
- The default workflow is patient-specific and expects seizure annotations from CHB-MIT summary files.

## Citation

If you use the dataset, cite the PhysioNet resource:

```text
Guttag, J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet.
https://doi.org/10.13026/C2K01R
```
