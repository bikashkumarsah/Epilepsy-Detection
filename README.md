# EEG Seizure Detection on CHB-MIT

This repository documents an EEG seizure detection study built on the CHB-MIT Scalp EEG Database. The central experiment uses a Stacked 1D-CNN for seizure vs normal classification, with both patient-specific and generalized training settings, plus interpretability and whole-recording analysis tools.

This README is intentionally focused on the experiment itself:

- what problem was studied
- what model architecture was used
- how the EEG was preprocessed
- how training and evaluation were designed
- what results were obtained

## Abstract

The main goal of this project is automatic seizure onset detection from multi-channel scalp EEG. The core workflow converts EDF recordings into fixed 2-second windows, trains a deep neural network on seizure and non-seizure segments, and evaluates performance using both segment-based and event-based criteria.

The main architecture used in the root pipeline is a dual-branch Stacked 1D-CNN inspired by Wang et al. (2021). One branch uses smaller temporal kernels and the other uses larger temporal kernels, allowing the model to capture both short-scale and broader temporal EEG patterns before fusing them for final classification.

The project also preserves additional experimental work under `experiments/wang_2021/`, including generalized cross-patient experiments, self-supervised pretraining, contrastive pretraining, and DANN/domain adaptation variants. The main README, however, emphasizes the architecture and results of the principal experiment pipeline.

## Headline Results

### Results At A Glance

| Setting | Accuracy | Segment Sensitivity | Specificity | Event Sensitivity | Seizures Detected | FDR (/hour) | Mean Latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Patient-specific aggregate | `98.65%` | `89.66%` | `99.23%` | `98.88%` | `177/179` | `1.14` | `3.60 s` |
| Patient-specific smaller run + analysis | `99.47%` | `90.43%` | `99.85%` | `100.00%` | `10/10` | `0.05` | `1.63 s` |
| Generalized cross-patient | `92.83%` | `83.44%` | `93.05%` | `82.76%` | `24/29` | `10.62` | `1.86 s` |

The most important pattern is that patient-specific training consistently outperforms generalized training, especially when you look at specificity and false detections per hour rather than accuracy alone.

## Problem Setting

Seizure detection from EEG is challenging because:

- seizure segments are rare relative to normal segments
- patterns vary significantly from patient to patient
- false positives matter clinically
- latency matters because earlier detection is more useful

For that reason, this project does not rely on accuracy alone. It tracks:

- segment-based accuracy, sensitivity, and specificity
- event-based seizure detection rate
- false detection rate per hour
- mean latency to detection

## Dataset

The experiments use the CHB-MIT Scalp EEG Database from PhysioNet.

- 24 subjects: `chb01` to `chb24`
- EDF EEG recordings
- seizure annotations parsed from subject summary files
- nominal sampling rate: `256 Hz`
- main working input shape per window: `23 x 512`

Expected dataset location:

```text
chb-mit-scalp-eeg-database-1.0.0/
```

Dataset source:

- [PhysioNet CHB-MIT page](https://physionet.org/content/chbmit/1.0.0/)
- [DOI](https://doi.org/10.13026/C2K01R)

## Experimental Pipeline

The root experiment pipeline follows this sequence:

1. Read EDF recordings and seizure summary metadata.
2. Standardize each recording to 23 EEG channels.
3. Convert recordings into 2-second windows.
4. Label each window as ictal or interictal.
5. Train a Stacked 1D-CNN.
6. Post-process model outputs into seizure alarms.
7. Evaluate both window-level and event-level performance.
8. Optionally generate interpretability and whole-file analysis plots.

### Method Diagram

```text
Raw EDF recordings + seizure timing metadata
                   |
                   v
      Channel standardization to 23 EEG channels
                   |
                   v
        2-second window extraction (512 samples)
                   |
                   v
    +-------------------------------------------+
    | ictal windows         | interictal windows |
    +-------------------------------------------+
                   |
                   v
   +-----------------------------------------------+
   | patient-specific K-fold CV OR generalized split |
   +-----------------------------------------------+
                   |
                   v
                 StackedCNN1D
          +------------------------+
          | Branch 1: Conv1d k=3   |
          | Branch 2: Conv1d k=5   |
          +------------------------+
                   |
                   v
      Concatenate -> Global Average Pooling
                   |
                   v
        Dropout -> Fully Connected -> 2 classes
                   |
                   v
        Seizure / Normal window-level prediction
                   |
                   v
       Post-processing with L=3 consecutive alarms
                   |
                   v
   Segment metrics + Event metrics + Analysis plots
```

### EEG Preprocessing And Window Extraction

The active preprocessing logic is implemented in `data_processing.py`.

Key design choices:

- window duration: `2.0 seconds`
- samples per window: `512`
- seizure windows can overlap for augmentation
- interictal windows are generally non-overlapping
- channels are padded or trimmed to `23`
- subject summary text files are parsed to recover seizure start/end times
- chunk-based EDF reading is used to reduce memory load on large recordings

The chunk-based approach is important because full EDF recordings can be large. Instead of requiring the full file to remain in memory for all training workflows, the active pipeline extracts windows in pieces while preserving the seizure/interictal labeling logic.

### Labels And Evaluation Units

There are two evaluation levels in this project:

- Segment-based: every 2-second window is classified individually.
- Event-based: alarms are formed from consecutive seizure predictions.

For event detection, the main root pipeline uses `L = 3`, meaning an event is counted when 3 consecutive windows are predicted as seizure.

## Main Architecture Used In The Core Experiment

The main model is `StackedCNN1D` in `model.py`.

### Input

The model receives an EEG window shaped as:

- channels: `23`
- time samples: `512`

So each example is effectively a multichannel 1D signal of shape:

```text
[23 channels, 512 samples]
```

### Architectural Idea

The model uses two parallel 1D convolutional branches:

- Branch 1 uses smaller kernels to capture fine-grained temporal patterns.
- Branch 2 uses larger kernels to capture broader temporal structure.

The outputs of both branches are concatenated, globally pooled, and passed through a small classifier.

### Layer-Level Summary

| Stage | Branch 1 | Branch 2 |
| --- | --- | --- |
| Input | `23 x 512` | `23 x 512` |
| Conv 1 | `Conv1d(23, 32, kernel=3, stride=2, padding=1)` | `Conv1d(23, 32, kernel=5, stride=2, padding=2)` |
| Block 1 follow-up | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` |
| Conv 2 | `Conv1d(32, 64, kernel=3, stride=2, padding=1)` | `Conv1d(32, 64, kernel=5, stride=2, padding=2)` |
| Block 2 follow-up | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` |
| Conv 3 | `Conv1d(64, 128, kernel=3, stride=1, padding=1)` | `Conv1d(64, 128, kernel=3, stride=1, padding=1)` |
| Block 3 follow-up | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` | `BatchNorm -> ReLU -> MaxPool1d(3, stride=1)` |
| Fusion | `Concatenate branch outputs` | `Concatenate branch outputs` |
| Pooling | `AdaptiveAvgPool1d(1)` | shared |
| Classifier | `Dropout(0.25) -> Linear(256,128) -> ReLU -> Linear(128,2)` | shared |

### Why This Architecture Was Used

The architecture is designed around a practical EEG assumption:

- small kernels help model local waveform changes
- larger kernels help capture broader temporal context
- combining both may improve seizure onset discrimination

Compared with a single-branch CNN, this design gives the model two temporal views of the same EEG window before classification.

### Interpretability Hook

The forward pass can optionally return feature maps. In analysis mode, the project uses the mean absolute activation over feature channels as a proxy temporal attention map. This makes it possible to visualize which parts of the 2-second EEG window most influenced the prediction.

## Training Design

### Patient-Specific Experiment

The patient-specific setting is the main experiment in `main.py` and `engine.py`.

### Protocol

- one model is trained per patient
- seizure windows are grouped by seizure event
- the number of folds `K` equals the number of seizure events for that patient
- in each fold, one seizure event is held out for testing
- interictal data is shuffled and split across folds
- training batches are balanced by randomly selecting interictal windows to match ictal volume

### Why This Matters

This protocol is more faithful to seizure-event evaluation than a random window split. It avoids leaking windows from the same seizure into both train and test sets.

### Optimization

The patient-specific root pipeline uses:

- Adam optimizer
- CrossEntropyLoss
- random interictal resampling as a class-balancing strategy

### Generalized Cross-Patient Experiment

The generalized setting is implemented in `generalized_train.py`.

### Protocol

- a single model is trained on multiple subjects
- test subjects are separate from training subjects
- the script accepts explicit `--train` and `--test` subject lists
- if `--test` is omitted, all remaining subjects become the test set

### Optimization Choices

The generalized training script adds stronger imbalance handling through:

- Focal Loss
- configurable interictal-to-ictal ratio
- train/test subject split control

This setting is much harder because seizure morphology differs across patients. The generalized results therefore give a more realistic cross-patient benchmark, but typically with more false positives.

## Additional Experimental Architectures Preserved In The Repository

The repository also preserves a broader research bundle in `experiments/wang_2021/`.

Those experiments include:

- self-supervised pretraining
- contrastive pretraining
- fine-tuning from pretrained encoders
- DANN-based domain adaptation
- alternative generalized training experiments

In particular, the preserved research code references:

- `pretrain.py`
- `pretrain_contrastive.py`
- `finetune.py`
- `main_generalized.py`
- `train_final_dann.py`

So while the main root experiment centers on the Stacked 1D-CNN, the broader project also explored:

- representation learning before supervised seizure classification
- cross-patient domain adaptation with gradient reversal
- more advanced generalized modeling strategies

## Results

The repository contains multiple recorded result artifacts from different runs. They do not all correspond to exactly the same configuration, so they should be interpreted as historical experimental results rather than a single perfectly unified benchmark sheet.

### A. Main Patient-Specific Aggregate Result

Source: `result.txt`

| Metric | Value |
| --- | ---: |
| Accuracy | `98.65%` |
| Segment Sensitivity | `89.66%` |
| Specificity | `99.23%` |
| Event Sensitivity | `98.88%` |
| Seizures Detected | `177 / 179` |
| False Detection Rate | `1.14 / hour` |
| Mean Latency | `3.60 s` |

Classification report from the same log:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Normal | `0.99` | `0.99` | `0.99` | `692,428` |
| Seizure | `0.88` | `0.90` | `0.89` | `44,604` |

Interpretation:

- very strong specificity
- very high event-level seizure detection
- low false alarm burden compared with the generalized setting
- better suited for patient-adapted deployment than a single shared model

### B. Smaller Patient-Specific Run With Advanced Analysis

Source: second block in `result.txt`

| Metric | Value |
| --- | ---: |
| Accuracy | `99.47%` |
| Segment Sensitivity | `90.43%` |
| Specificity | `99.85%` |
| Event Sensitivity | `100.00%` |
| Seizures Detected | `10 / 10` |
| False Detection Rate | `0.05 / hour` |
| Mean Latency | `1.63 s` |

This run also generated advanced analysis outputs such as:

- seizure-window interpretability plots
- normal-window interpretability plots
- whole-file timelines like `chb01_15_timeline.png`

This is best interpreted as a focused smaller experiment or demonstration run, not the main benchmark across the larger dataset.

### C. Generalized Cross-Patient Result

Source: `generalized_result.txt`

| Metric | Value |
| --- | ---: |
| Accuracy | `92.83%` |
| Segment Sensitivity | `83.44%` |
| Specificity | `93.05%` |
| Event Sensitivity | `82.76%` |
| Seizures Detected | `24 / 29` |
| False Detection Rate | `10.62 / hour` |
| Mean Latency | `1.86 s` |

Classification report from the recorded generalized metrics block:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Normal | `1.00` | `0.93` | `0.96` | `162,478` |
| Seizure | `0.22` | `0.83` | `0.34` | `3,751` |

Interpretation:

- the generalized model still detects many seizures
- false detections increase sharply compared with the patient-specific mode
- seizure precision is much lower, reflecting the difficulty of cross-patient generalization

### D. Historical Exported Report Package

Source: `EEG_Report_Graphs_Download/10_Performance_Report_Summary.txt`

| Metric | Patient-Specific Exported Report |
| --- | ---: |
| Accuracy | `98.37%` |
| Segment Sensitivity | `82.37%` |
| Specificity | `99.02%` |
| Precision | `78.0%` |
| Event Sensitivity | `98.94%` |
| Seizures Detected | `186 / 188` |
| False Detection Rate | `1.26 / hour` |
| Mean Latency | `2.51 s` |

This exported report package is clearly from a different historical run than the current `result.txt` aggregate. It is still useful because it confirms the same overall conclusion:

- patient-specific training is consistently the strongest approach in this project
- seizure detection is high at the event level
- false alarm rate remains much lower than in generalized operation

## Discussion: Patient-Specific Vs Generalized Behavior

The recorded results show a clear and consistent gap between the two training settings.

| Aspect | Patient-Specific | Generalized |
| --- | --- | --- |
| Training target | One model per subject | One shared model across subjects |
| Segment accuracy | Higher | Lower |
| Specificity | Very high | Noticeably lower |
| Event detection | Near-complete in the main recorded runs | Useful but less complete |
| False detection rate | Low | Much higher |
| Main difficulty | Need enough data for each subject | Strong inter-patient variability |

Why patient-specific behaves better:

- the model only needs to learn one subject's EEG morphology and baseline rhythms
- seizure signatures are more internally consistent within a subject than across subjects
- train/test separation happens at the seizure-event level, but still within the same patient distribution
- this leads to cleaner decision boundaries and far fewer false alarms

Why generalized behavior is harder:

- the same model must cover seizure and non-seizure patterns from many different patients
- EEG baselines, channel dynamics, and seizure morphology vary substantially across subjects
- the result is that many seizures are still detected, but precision and false alarm rate degrade

Practical implication:

- patient-specific mode is the strongest setting in this repository when subject-specific data is available
- generalized mode is better viewed as a population-level baseline or transfer-learning setting
- the preserved experimental work on pretraining and DANN makes sense in this context, because cross-patient performance is exactly where representation learning and domain adaptation may help most

## Advanced Analysis And Interpretability

The project includes a separate analysis workflow for understanding model behavior beyond raw metrics.

Two main analysis modes are implemented:

- single-window interpretability
- whole-file timeline analysis

### Single-Window Interpretability

For a selected EEG window, the analysis pipeline produces:

- predicted class
- confidence
- temporal attention proxy
- overlay of attention and raw EEG waveform

This helps answer:

- which part of the 2-second window drove the decision
- whether the network is reacting to localized abnormal activity

### Whole-File Analysis

For a selected EDF file, the analysis pipeline:

- scans the recording window by window
- produces prediction timelines
- overlays ground-truth seizure regions
- saves figure outputs for review

This is useful for studying:

- when the model starts firing during a seizure
- how stable predictions are during normal periods
- how false positives appear over time

## Reproducing The Experiment

### Install dependencies

Core ML dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Backend:

```bash
cd backend
pip install -r requirements.txt
```

Frontend:

```bash
cd frontend
npm install
```

### Download the dataset

Full dataset:

```bash
mkdir -p chb-mit-scalp-eeg-database-1.0.0
cd chb-mit-scalp-eeg-database-1.0.0
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/
cd ..
```

Small starter subset:

```bash
mkdir -p chb-mit-scalp-eeg-database-1.0.0
cd chb-mit-scalp-eeg-database-1.0.0
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/chb01/
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/chbmit/1.0.0/chb02/
cd ..
```

### Run the main patient-specific experiment

```bash
python main.py
```

Note: the current root `main.py` uses constants near the top of the file for:

- subject list
- number of epochs
- learning rate
- event post-processing parameter

### Run generalized training

```bash
python generalized_train.py --train chb01,chb02,chb03 --test chb04,chb05
```

Optional arguments include:

- `--epochs`
- `--lr`
- `--batch`
- `--ratio`
- `--alpha`
- `--gamma`

### Run advanced analysis

```bash
python run_advanced_analysis.py --subject chb01
python run_advanced_analysis.py --subject chb01 --file chb01_03.edf
```

### Start the web application

Backend:

```bash
cd backend
python app.py
```

Frontend:

```bash
cd frontend
npm start
```

## Minimal Code Guide

For readers who want only the main experiment entry points:

- `main.py`: patient-specific experiment
- `generalized_train.py`: generalized cross-patient experiment
- `data_processing.py`: EEG loading and window generation
- `model.py`: Stacked 1D-CNN
- `engine.py`: training and event-level evaluation logic
- `analysis.py`: interpretability and timeline generation
- `run_advanced_analysis.py`: run analysis on trained models

## Limitations

- The dataset is not included in the repository.
- Historical result files come from multiple runs, so some reported totals differ across artifacts.
- Patient-specific training currently depends on constants in `main.py` rather than a complete CLI.
- Generalized operation still suffers from a substantially higher false detection rate.
- The dashboard parser currently emphasizes aggregate metrics over full historical per-patient reconstruction.

## Takeaway

The main experimental conclusion of this project is clear:

- a Stacked 1D-CNN with patient-specific training performs very well on CHB-MIT
- event-level seizure detection is especially strong in the patient-specific setting
- generalized seizure detection is feasible, but much noisier
- interpretability and whole-file analysis make the results more explainable than raw metrics alone

## Citation

If you use the dataset, cite:

```text
Guttag, J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet.
https://doi.org/10.13026/C2K01R
```

If you discuss the architecture inspiration, also reference the Wang et al. seizure detection work that motivated the Stacked 1D-CNN design used here.
