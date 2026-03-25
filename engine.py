"""
Training and evaluation utilities for patient-specific seizure detection.
"""

import copy
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import EEGDataset
from model import StackedCNN1D

WindowSample = Tuple[np.ndarray, Dict[str, Any]]
Prediction = Dict[str, Any]


def custom_collate_fn(batch):
    """Batch tensors while keeping sample metadata as a plain list."""
    windows = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    metadata = [item[2] for item in batch]

    windows_batch = torch.stack(windows)
    labels_batch = torch.stack(labels)
    return windows_batch, labels_batch, metadata


def _build_loader(data: Sequence[WindowSample], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        EEGDataset(list(data)),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=custom_collate_fn,
    )


def _split_interictal_folds(interictal_data: Sequence[WindowSample], num_folds: int) -> List[List[WindowSample]]:
    shuffled = list(interictal_data)
    random.shuffle(shuffled)

    folds: List[List[WindowSample]] = [[] for _ in range(num_folds)]
    for index, sample in enumerate(shuffled):
        folds[index % num_folds].append(sample)

    return folds


def _sample_balanced_training_data(
    train_ictal_data: Sequence[WindowSample],
    train_interictal_data: Sequence[WindowSample],
) -> List[WindowSample]:
    balanced_train_data = list(train_ictal_data)
    if not train_ictal_data or not train_interictal_data:
        return balanced_train_data

    sample_size = min(len(train_ictal_data), len(train_interictal_data))
    if len(train_interictal_data) > sample_size:
        sampled_interictal = random.sample(list(train_interictal_data), sample_size)
    else:
        sampled_interictal = list(train_interictal_data)

    balanced_train_data.extend(sampled_interictal)
    random.shuffle(balanced_train_data)
    return balanced_train_data


def _train_one_epoch(
    model: StackedCNN1D,
    train_data: Sequence[WindowSample],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
) -> float:
    if not train_data:
        return float("nan")

    model.train()
    loader = _build_loader(train_data, batch_size=batch_size, shuffle=True)
    running_loss = 0.0

    for windows, labels, _ in loader:
        windows = windows.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(windows)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

    return running_loss / len(train_data)


def _evaluate_model(
    model: StackedCNN1D,
    test_data: Sequence[WindowSample],
    device: torch.device,
    batch_size: int,
) -> List[Prediction]:
    if not test_data:
        return []

    model.eval()
    predictions: List[Prediction] = []
    loader = _build_loader(test_data, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for windows, labels, metadata in loader:
            windows = windows.to(device)
            labels = labels.to(device)
            outputs = model(windows)
            predicted = outputs.argmax(dim=1)

            for index in range(len(labels)):
                predictions.append(
                    {
                        "true_label": labels[index].item(),
                        "pred_label": predicted[index].item(),
                        "file": metadata[index]["file"],
                        "start_sample": metadata[index]["start_sample"],
                        "seizure_id": metadata[index]["seizure_id"],
                    }
                )

    return predictions


def _compute_prediction_accuracy(predictions: Sequence[Prediction]) -> float:
    if not predictions:
        return 0.0

    correct = sum(pred["true_label"] == pred["pred_label"] for pred in predictions)
    return correct / len(predictions)


def train_and_evaluate_patient(
    patient_id,
    processor,
    device,
    epochs=30,
    lr=0.001,
    batch_size=32,
    models_dir=None,
):
    """
    Train and evaluate a patient-specific model with seizure-based cross-validation.
    """
    ictal_data, interictal_data, all_seizures = processor.load_subject_data(
        patient_id,
        for_training=True,
        use_chunked=True,
    )

    seizures_dict = defaultdict(list)
    for window, metadata in ictal_data:
        seizures_dict[metadata["seizure_id"]].append((window, metadata))

    seizure_ids = list(seizures_dict.keys())
    num_folds = len(seizure_ids)
    if num_folds < 2:
        print(f"   Subject {patient_id} has fewer than 2 seizures ({num_folds}). Skipping CV.")
        return None, all_seizures

    interictal_folds = _split_interictal_folds(interictal_data, num_folds)
    all_fold_results = []
    best_model_state = None
    best_fold_accuracy = -1.0

    print(f"\nStarting {num_folds}-fold cross-validation for subject {patient_id}...")

    for fold_index, test_seizure_id in enumerate(seizure_ids):
        print(f"\n--- Fold {fold_index + 1}/{num_folds} ---")

        train_seizure_ids = [seizure_id for seizure_id in seizure_ids if seizure_id != test_seizure_id]
        train_ictal_data = [item for seizure_id in train_seizure_ids for item in seizures_dict[seizure_id]]
        test_ictal_data = seizures_dict[test_seizure_id]
        train_interictal_data = [
            item
            for index, fold in enumerate(interictal_folds)
            if index != fold_index
            for item in fold
        ]
        test_interictal_data = list(interictal_folds[fold_index])

        print(f"   Train: {len(train_ictal_data)} ictal, {len(train_interictal_data)} interictal")
        print(f"   Test:  {len(test_ictal_data)} ictal, {len(test_interictal_data)} interictal")

        if not train_ictal_data or not train_interictal_data:
            print("   Skipping fold because the training split does not contain both classes.")
            continue

        model = StackedCNN1D(n_channels=23, n_classes=2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch_index in range(epochs):
            balanced_train_data = _sample_balanced_training_data(
                train_ictal_data,
                train_interictal_data,
            )
            epoch_loss = _train_one_epoch(
                model,
                balanced_train_data,
                criterion,
                optimizer,
                device,
                batch_size,
            )

            if (epoch_index + 1) in {1, epochs} or (epoch_index + 1) % 10 == 0:
                print(f"     Epoch {epoch_index + 1}/{epochs} - loss: {epoch_loss:.4f}")

        fold_predictions = _evaluate_model(
            model,
            test_ictal_data + test_interictal_data,
            device,
            batch_size,
        )
        all_fold_results.append(fold_predictions)

        fold_accuracy = _compute_prediction_accuracy(fold_predictions)
        print(f"   Fold accuracy: {fold_accuracy * 100:.2f}%")

        if fold_accuracy >= best_fold_accuracy:
            best_fold_accuracy = fold_accuracy
            best_model_state = copy.deepcopy(model.state_dict())

    if models_dir and best_model_state is not None:
        os.makedirs(models_dir, exist_ok=True)
        model_save_path = os.path.join(models_dir, f"{patient_id}_best_model.pth")
        torch.save(best_model_state, model_save_path)
        print(f"   Saved best fold model to {model_save_path}")

    if not all_fold_results:
        return None, all_seizures

    return all_fold_results, all_seizures


def calculate_event_metrics(
    predictions_by_file,
    L=3,
    sampling_rate=256,
    window_size_samples=512,
):
    """
    Calculate event-based metrics after post-processing with L consecutive alarms.
    """
    n_seizures_detected = 0
    total_interictal_hours = 0.0
    false_detections = 0
    latencies = []
    all_true_seizure_ids = set()
    window_duration_sec = window_size_samples / sampling_rate

    for file_name, predictions in predictions_by_file.items():
        del file_name
        predictions = sorted(predictions, key=lambda item: item["start_sample"])

        seizure_predictions = defaultdict(list)
        for prediction in predictions:
            if prediction["seizure_id"]:
                seizure_predictions[prediction["seizure_id"]].append(prediction)

        all_true_seizure_ids.update(seizure_predictions.keys())
        total_interictal_hours += (
            sum(window_duration_sec for prediction in predictions if not prediction["seizure_id"]) / 3600.0
        )

        detection_streak = 0
        detected_in_file = set()

        for prediction in predictions:
            if prediction["pred_label"] == 1:
                detection_streak += 1
            else:
                detection_streak = 0

            if detection_streak < L:
                continue

            alarm_time_sample = prediction["start_sample"]
            is_true_positive = False

            for seizure_id, seizure_windows in seizure_predictions.items():
                seizure_start_sample = min(item["start_sample"] for item in seizure_windows)
                seizure_end_sample = (
                    max(item["start_sample"] for item in seizure_windows) + window_size_samples
                )

                if seizure_start_sample <= alarm_time_sample <= seizure_end_sample:
                    if seizure_id not in detected_in_file:
                        latency = (alarm_time_sample - seizure_start_sample) / sampling_rate
                        latencies.append(latency)
                        detected_in_file.add(seizure_id)
                    is_true_positive = True
                    break

            if not is_true_positive:
                false_detections += 1

            detection_streak = 0

        n_seizures_detected += len(detected_in_file)

    total_seizures = len(all_true_seizure_ids)
    sensitivity = (n_seizures_detected / total_seizures) * 100 if total_seizures > 0 else 0.0
    fdr = false_detections / total_interictal_hours if total_interictal_hours > 0 else 0.0
    mean_latency = float(np.mean(latencies)) if latencies else float("nan")

    return sensitivity, fdr, mean_latency, n_seizures_detected, total_seizures
