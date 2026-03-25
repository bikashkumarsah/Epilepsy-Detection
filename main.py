"""
Command-line entry point for training, evaluation, and post-hoc analysis.
"""

import argparse
import glob
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from analysis import EEGInterpretabilityEngine, WholeFileAnalyzer
from data_processing import CHBMITDataProcessor
from engine import calculate_event_metrics, train_and_evaluate_patient
from model import StackedCNN1D


@dataclass(frozen=True)
class ExperimentConfig:
    data_dir: str
    models_dir: str
    analysis_dir: str
    subjects: Tuple[str, ...]
    epochs: int
    learning_rate: float
    batch_size: int
    overlap_ictal: float
    post_process_l: int
    seed: int
    run_analysis: bool


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Train a patient-specific seizure detector on the CHB-MIT dataset.",
    )
    parser.add_argument(
        "--data-dir",
        default="chb-mit-scalp-eeg-database-1.0.0",
        help="Path to the extracted CHB-MIT dataset root.",
    )
    parser.add_argument(
        "--models-dir",
        default="trained_models",
        help="Directory where trained model weights will be saved.",
    )
    parser.add_argument(
        "--analysis-dir",
        default="analysis_results",
        help="Directory where analysis plots will be saved.",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=["chb01", "chb02"],
        help="Subject IDs to train and evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs per fold.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and evaluation.")
    parser.add_argument(
        "--overlap-ictal",
        type=float,
        default=0.8,
        help="Overlap ratio for ictal window augmentation during training.",
    )
    parser.add_argument(
        "--post-process-l",
        type=int,
        default=3,
        help="Number of consecutive positive windows required for an alarm.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip interpretability plots and whole-file analysis.",
    )

    args = parser.parse_args()
    return ExperimentConfig(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        analysis_dir=args.analysis_dir,
        subjects=tuple(args.subjects),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        overlap_ictal=args.overlap_ictal,
        post_process_l=args.post_process_l,
        seed=args.seed,
        run_analysis=not args.skip_analysis,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_output_dirs(config: ExperimentConfig) -> None:
    os.makedirs(config.models_dir, exist_ok=True)
    if config.run_analysis:
        os.makedirs(config.analysis_dir, exist_ok=True)


def print_segment_metrics(true_labels: Sequence[int], pred_labels: Sequence[int]) -> None:
    cm = confusion_matrix(true_labels, pred_labels, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    seg_sensitivity = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0.0
    seg_specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0.0
    seg_accuracy = ((tp + tn) / (tp + tn + fp + fn)) * 100 if (tp + tn + fp + fn) > 0 else 0.0

    print("Segment-based metrics:")
    print(f"   Accuracy:    {seg_accuracy:.2f}%")
    print(f"   Sensitivity: {seg_sensitivity:.2f}%")
    print(f"   Specificity: {seg_specificity:.2f}%")
    print("\nClassification report:")
    print(
        classification_report(
            true_labels,
            pred_labels,
            labels=[0, 1],
            target_names=["Normal", "Seizure"],
            zero_division=0,
        )
    )


def run_advanced_analysis(
    config: ExperimentConfig,
    processor: CHBMITDataProcessor,
    device: torch.device,
) -> None:
    analysis_subject_id = config.subjects[0]
    model_path = os.path.join(config.models_dir, f"{analysis_subject_id}_best_model.pth")

    print("\n" + "=" * 70)
    print("RUNNING ADVANCED ANALYSIS")
    print("=" * 70)

    if not os.path.exists(model_path):
        print(f"Best model not found at {model_path}. Skipping analysis.")
        return

    model = StackedCNN1D(n_channels=23)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    interpreter = EEGInterpretabilityEngine(model, device, sampling_rate=processor.sampling_rate)
    ictal_windows, interictal_windows, _ = processor.load_subject_data(
        analysis_subject_id,
        for_training=False,
        use_chunked=False,
    )

    if ictal_windows:
        window, metadata = ictal_windows[0]
        metadata = dict(metadata)
        metadata["window"] = window
        report = interpreter.analyze_single_window(window, metadata)
        interpreter.create_visualization(
            report,
            save_path=os.path.join(config.analysis_dir, "seizure_window_analysis.png"),
        )
    else:
        print(f"No seizure windows found for {analysis_subject_id}.")

    if interictal_windows:
        window, metadata = interictal_windows[0]
        metadata = dict(metadata)
        metadata["window"] = window
        report = interpreter.analyze_single_window(window, metadata)
        interpreter.create_visualization(
            report,
            save_path=os.path.join(config.analysis_dir, "normal_window_analysis.png"),
        )
    else:
        print(f"No interictal windows found for {analysis_subject_id}.")

    analyzer = WholeFileAnalyzer(model, processor, device)
    subject_dir = os.path.join(config.data_dir, analysis_subject_id)
    seizures_info = processor.load_subject_summary(subject_dir)
    seizure_files = sorted({item["file"] for item in seizures_info})
    all_files = sorted(os.path.basename(path) for path in glob.glob(os.path.join(subject_dir, "*.edf")))
    normal_files = sorted(set(all_files) - set(seizure_files))

    if seizure_files:
        analyzer.analyze_file(analysis_subject_id, seizure_files[0], save_dir=config.analysis_dir)
    else:
        print(f"No seizure files found for {analysis_subject_id}.")

    if normal_files:
        analyzer.analyze_file(analysis_subject_id, normal_files[0], save_dir=config.analysis_dir)
    else:
        print(f"No normal-only files found for {analysis_subject_id}.")


def main() -> None:
    config = parse_args()

    print("CHB-MIT EEG seizure detection pipeline")
    print("=" * 70)
    print(f"Subjects: {', '.join(config.subjects)}")
    print(f"Epochs per fold: {config.epochs}")
    print(f"Output models: {config.models_dir}")
    print(f"Analysis enabled: {config.run_analysis}")

    if not os.path.isdir(config.data_dir):
        print(f"\nDataset not found at: {config.data_dir}")
        print("Download and extract CHB-MIT first. See README.md for setup instructions.")
        return

    set_seed(config.seed)
    ensure_output_dirs(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    processor = CHBMITDataProcessor(
        data_dir=config.data_dir,
        overlap_ictal=config.overlap_ictal,
    )

    all_subject_results = []
    for subject_id in config.subjects:
        fold_results, _ = train_and_evaluate_patient(
            subject_id,
            processor,
            device,
            epochs=config.epochs,
            lr=config.learning_rate,
            batch_size=config.batch_size,
            models_dir=config.models_dir,
        )
        if fold_results:
            all_subject_results.extend(item for fold in fold_results for item in fold)

    if not all_subject_results:
        print("\nNo evaluation results were generated. Check whether the selected subjects have enough seizures.")
        return

    print("\n" + "=" * 70)
    print("FINAL EVALUATION ACROSS ALL TESTED FOLDS")
    print("=" * 70)

    true_labels = [prediction["true_label"] for prediction in all_subject_results]
    pred_labels = [prediction["pred_label"] for prediction in all_subject_results]
    print_segment_metrics(true_labels, pred_labels)

    predictions_by_file = defaultdict(list)
    for prediction in all_subject_results:
        predictions_by_file[prediction["file"]].append(prediction)

    event_sensitivity, fdr, mean_latency, detected, total = calculate_event_metrics(
        predictions_by_file,
        L=config.post_process_l,
        sampling_rate=processor.sampling_rate,
        window_size_samples=processor.samples_per_window,
    )
    print("Event-based metrics:")
    print(f"   Sensitivity: {event_sensitivity:.2f}% ({detected}/{total} seizures detected)")
    print(f"   FDR:         {fdr:.2f} per hour")
    print(f"   Latency:     {mean_latency:.2f} seconds")

    if config.run_analysis:
        run_advanced_analysis(config, processor, device)


if __name__ == "__main__":
    main()
