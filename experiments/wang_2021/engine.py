# file: engine.py

"""
Contains the core training and evaluation engine, which implements the
patient-specific, event-based K-fold cross-validation and the
RS-DA (Random Selection & Data Augmentation) training strategy
from Wang et al. (2021).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import random
from collections import defaultdict
import os 

from model import StackedCNN1D
from dataset import EEGDataset

def custom_collate_fn(batch):
    """
    Custom collate function to handle batches of data with metadata.
    This function correctly batches the tensor data while keeping the
    metadata as a simple list of dictionaries.
    """
    # Separate the batch into windows, labels, and metadata
    windows = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    metadata = [item[2] for item in batch]
    
    # Use torch.stack to create a batch tensor for windows and labels
    windows_batch = torch.stack(windows)
    labels_batch = torch.stack(labels)
    
    # Return the batched tensors and the list of metadata dictionaries
    return windows_batch, labels_batch, metadata



def train_and_evaluate_patient(patient_id, processor, device, epochs=30, lr=0.001, batch_size=32,models_dir=None):
    """
    Implements the full patient-specific training and evaluation pipeline.

    This function encapsulates the two key contributions of the paper's method:
    1.  **Event-based K-fold Cross-Validation:** The model is trained K times,
        where K is the number of seizures. Each time, one seizure event is
        held out for testing, ensuring that every seizure is evaluated.
    2.  **RS-DA Strategy:** During training, each batch is balanced by randomly
        selecting a subset of interictal (normal) samples to match the number
        of augmented ictal (seizure) samples.

    Args:
        patient_id (str): The identifier of the patient to train/evaluate.
        processor (CHBMITDataProcessor): The data processor instance.
        device (torch.device): The device to run training on ('cpu' or 'cuda').
        epochs (int): Number of training epochs for each fold.
        lr (float): Learning rate for the Adam optimizer.
        batch_size (int): The size of mini-batches for training.

    Returns:
        tuple: A tuple containing:
            - list: A flat list of all prediction results from all test folds.
            - list: A list of seizure information for the patient.
    """
    # 1. Load all data for the patient, with ictal augmentation enabled.
    ictal_data, interictal_data, all_seizures = processor.load_subject_data(patient_id, for_training=True)
    
    # Group ictal data by seizure event to facilitate K-fold splitting.
    seizures_dict = defaultdict(list)
    for window, meta in ictal_data:
        seizures_dict[meta['seizure_id']].append((window, meta))
    
    seizure_ids = list(seizures_dict.keys())
    K = len(seizure_ids)
    if K < 2:
        print(f"   ⚠️ Subject {patient_id} has fewer than 2 seizures ({K}). Skipping K-fold CV.")
        return None, None

    # Split interictal data into K parts for the cross-validation folds.
    random.shuffle(interictal_data)
    fold_size = len(interictal_data) // K
    interictal_folds = []
    for i in range(K):
        start = i * fold_size
        # For the last fold, take all remaining elements
        end = (i + 1) * fold_size if i < K - 1 else len(interictal_data)
        interictal_folds.append(interictal_data[start:end])

    all_fold_results = []
    
    print(f"\n🚀 Starting {K}-Fold Cross-Validation for patient {patient_id}...")

    # 2. Begin Event-based K-fold Cross-Validation Loop
    for k in range(K):
        print(f"\n--- Fold {k+1}/{K} ---")
        
        model = StackedCNN1D(n_channels=23, n_classes=2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # a. Create Train/Test splits for the current fold
        test_seizure_id = seizure_ids[k]
        train_seizure_ids = [sid for sid in seizure_ids if sid != test_seizure_id]
        
        train_ictal_data = [item for sid in train_seizure_ids for item in seizures_dict[sid]]
        test_ictal_data = seizures_dict[test_seizure_id]

        train_interictal_data = [item for i, fold in enumerate(interictal_folds) if i != k for item in fold]
        test_interictal_data = list(interictal_folds[k])

        print(f"   Train: {len(train_ictal_data)} ictal, {len(train_interictal_data)} interictal samples")
        print(f"   Test:  {len(test_ictal_data)} ictal, {len(test_interictal_data)} interictal samples")

        # b. Training Loop with RS-DA Strategy
        model.train()
        for epoch in range(epochs):
            # RS-DA: Randomly select interictal data to match ictal data size
            random.shuffle(train_interictal_data)
            balanced_interictal_train = train_interictal_data[:len(train_ictal_data)]
            
            balanced_train_data = train_ictal_data + balanced_interictal_train
            random.shuffle(balanced_train_data)
            
            # Manual batching for training
            for i in range(0, len(balanced_train_data), batch_size):
                batch_data = balanced_train_data[i:i + batch_size]
                windows = torch.FloatTensor(np.array([item[0] for item in batch_data])).to(device)
                labels = torch.LongTensor([item[1]['label'] for item in batch_data]).to(device)
                
                optimizer.zero_grad()
                outputs = model(windows)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f"     Epoch {epoch+1}/{epochs} complete.")
        
        # c. Evaluation on the held-out fold
        model.eval()
        fold_predictions = []
        with torch.no_grad():
            test_data = test_ictal_data + test_interictal_data
            test_loader = DataLoader(
                EEGDataset(test_data), 
                batch_size=batch_size, 
                shuffle=False, 
                collate_fn=custom_collate_fn
            )
            
            for windows, labels, metadata in test_loader:
                windows, labels = windows.to(device), labels.to(device)
                outputs = model(windows)
                _, predicted = torch.max(outputs.data, 1)
                
                for i in range(len(labels)):
                    fold_predictions.append({
                        'true_label': labels[i].item(),
                        'pred_label': predicted[i].item(),
                        'file': metadata[i]['file'],
                        'start_sample': metadata[i]['start_sample'],
                        'seizure_id': metadata[i]['seizure_id']
                    })
        all_fold_results.append(fold_predictions)

        if k == K - 1 and models_dir:
            model_save_path = os.path.join(models_dir, f"{patient_id}_final_model.pth")
            torch.save(model.state_dict(), model_save_path)
            print(f"   💾 Saved final model for patient {patient_id} to {model_save_path}")

    return all_fold_results, all_seizures
        
   
def calculate_event_metrics(predictions_by_file, L=3, sampling_rate=256):
    """
    Calculates event-based metrics (Sensitivity, FDR, Latency) using post-processing.

    An event is detected if 'L' consecutive windows are classified as seizure.

    Args:
        predictions_by_file (dict): A dictionary mapping file names to lists of predictions.
        L (int): The number of consecutive positive detections required for an alarm.
        sampling_rate (int): The EEG sampling rate.

    Returns:
        tuple: A tuple containing (sensitivity, fdr, mean_latency, n_detected, n_total).
    """
    n_seizures_detected = 0
    total_interictal_hours = 0
    false_detections = 0
    latencies = []
    
    all_true_seizure_ids = set()

    for file, preds in predictions_by_file.items():
        preds.sort(key=lambda x: x['start_sample'])
        
        true_seizures_in_file = {p['seizure_id'] for p in preds if p['seizure_id']}
        all_true_seizure_ids.update(true_seizures_in_file)
        
        interictal_duration_sec = sum(2.0 for p in preds if not p['seizure_id'])
        total_interictal_hours += interictal_duration_sec / 3600.0

        detection_streak = 0
        detected_in_file = set()

        for i in range(len(preds)):
            if preds[i]['pred_label'] == 1:
                detection_streak += 1
            else:
                detection_streak = 0
            
            if detection_streak >= L:
                alarm_time_sample = preds[i]['start_sample']
                is_tp = False
                for seizure_id in true_seizures_in_file:
                    seizure_preds = [p for p in preds if p['seizure_id'] == seizure_id]
                    if not seizure_preds: continue
                    seizure_start_sample = min(p['start_sample'] for p in seizure_preds)
                    seizure_end_sample = max(p['start_sample'] for p in seizure_preds) + 512

                    if seizure_start_sample <= alarm_time_sample <= seizure_end_sample:
                        if seizure_id not in detected_in_file:
                            latency = (alarm_time_sample - seizure_start_sample) / sampling_rate
                            latencies.append(latency)
                            detected_in_file.add(seizure_id)
                        is_tp = True
                        break
                
                if not is_tp:
                    false_detections += 1
                detection_streak = 0  # Reset after alarm
        
        n_seizures_detected += len(detected_in_file)

    total_seizures = len(all_true_seizure_ids)
    sensitivity = (n_seizures_detected / total_seizures) * 100 if total_seizures > 0 else 0
    fdr = false_detections / total_interictal_hours if total_interictal_hours > 0 else 0
    mean_latency = np.mean(latencies) if latencies else float('nan')

    return sensitivity, fdr, mean_latency, n_seizures_detected, total_seizures