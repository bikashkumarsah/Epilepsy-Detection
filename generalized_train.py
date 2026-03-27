#!/usr/bin/env python
"""
generalized_train.py
====================
Train a single Stacked 1D-CNN model on EEG windows from a user-specified set of
subjects (training set) and evaluate it on another subject set (test set).

Example usage:
    python generalized_train.py --train chb01,chb02,chb03 --test chb04
If --test is omitted, all subjects **not** in the training list are used for
testing.  Results (stdout/stderr) are logged to *generalized_result.txt*.
"""
import os
import sys
import glob
import random
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.functional import softmax

from model import StackedCNN1D
from data_processing import CHBMITDataProcessor
from dataset import EEGDataset
from engine import calculate_event_metrics, custom_collate_fn

# -----------------------------------------------------------------------------
# Logging helper – duplicate console output to a file
# -----------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

_log_fp = open('generalized_result.txt', 'a', encoding='utf-8')
_log_fp.write("\n\n===== Generalized run: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + " =====\n")
sys.stdout = _Tee(sys.stdout, _log_fp)
sys.stderr = _Tee(sys.stderr, _log_fp)

# -----------------------------------------------------------------------------
# Constants – adjust if necessary
# -----------------------------------------------------------------------------
DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
SUBJECTS_ALL = [f"chb{str(i).zfill(2)}" for i in range(1, 25)]  # chb01-chb24
EPOCHS_DEFAULT = 30
LR_DEFAULT = 1e-3
BATCH_SIZE_DEFAULT = 32
L_PARAM = 3  # event detection streak length

# Directory to store trained generalized models
MODELS_DIR = 'trained_models'

# -----------------------------------------------------------------------------
# Build a processor with backward-compat shims (same as analysis script)
# -----------------------------------------------------------------------------
import pyedflib  # noqa: E402 – after PATH setup

def build_processor() -> CHBMITDataProcessor:
    p = CHBMITDataProcessor(data_dir=DATA_DIR, overlap_ictal=0.8)

    # wrapper: load_subject_data
    def _load_subject_data(sid, for_training=True):
        ictal, interictal = p.load_subject_data_chunked(sid)
        subj_dir = os.path.join(p.data_dir, sid)
        seizures = p.load_subject_summary(subj_dir)
        return ictal, interictal, seizures
    p.load_subject_data = _load_subject_data  # type: ignore

    # wrapper: load_edf_file
    import numpy as np  # noqa: E402
    def _load_edf(path):
        try:
            with pyedflib.EdfReader(path) as f:
                n_ch = f.signals_in_file
                labels = f.getSignalLabels()
                sig = np.array([f.readSignal(i) for i in range(n_ch)], dtype=np.float32)
            if sig.shape[0] > 23:
                sig = sig[:23, :]
            elif sig.shape[0] < 23:
                sig = np.vstack([sig, np.zeros((23 - sig.shape[0], sig.shape[1]), dtype=np.float32)])
            return sig, labels
        except Exception as e:
            print(f"   ❌ Error loading {path}: {e}")
            return None, None
    p.load_edf_file = _load_edf  # type: ignore

    return p

# -----------------------------------------------------------------------------
# Training utilities
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Focal Loss implementation ----------------------------------------------------
# -----------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal Loss for binary/seizure detection in multi-class logits (Normal vs Seizure)."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: [batch, 2] raw outputs.
            targets: [batch] 0/1 labels.
        """
        probs = F.softmax(logits, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        focal_term = (1 - p_t) ** self.gamma
        loss = -alpha_t * focal_term * torch.log(p_t + 1e-8)
        return loss.mean()

def train_model(model, device, train_ictal, train_interictal, *,
                epochs=EPOCHS_DEFAULT, lr=LR_DEFAULT, batch_size=BATCH_SIZE_DEFAULT,
                interictal_ratio=1.0, alpha=0.25, gamma=2.0):
    """Train with weighted CrossEntropy and RS-DA balancing.

    Args:
        interictal_ratio: how many interictal samples per ictal sample (1.0 = equal).
    """

    # ----- Focal Loss to address imbalance -----
    criterion = FocalLoss(alpha=alpha, gamma=gamma)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    print(f"Using Focal Loss with alpha={alpha}, gamma={gamma}\n")

    for epoch in range(epochs):
        random.shuffle(train_interictal)
        n_inter_keep = int(len(train_ictal) * interictal_ratio)
        interictal_selected = train_interictal[:n_inter_keep]
        train_batch = train_ictal + interictal_selected
        random.shuffle(train_batch)

        for i in range(0, len(train_batch), batch_size):
            batch = train_batch[i:i + batch_size]
            windows = torch.FloatTensor(np.array([b[0] for b in batch])).to(device)
            labels = torch.LongTensor([b[1]['label'] for b in batch]).to(device)

            optimizer.zero_grad()
            outputs = model(windows)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} completed.")

# -----------------------------------------------------------------------------
# Evaluation utility
# -----------------------------------------------------------------------------

def evaluate_model(model, device, test_data, batch_size=BATCH_SIZE_DEFAULT):
    model.eval()
    predictions = []
    with torch.no_grad():
        loader = DataLoader(EEGDataset(test_data), batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
        for windows, labels, metadata in loader:
            windows, labels = windows.to(device), labels.to(device)
            outputs = model(windows)
            _, preds = torch.max(outputs.data, 1)
            for i in range(len(labels)):
                res = {
                    'true_label': labels[i].item(),
                    'pred_label': preds[i].item(),
                    'file': metadata[i]['file'],
                    'start_sample': metadata[i]['start_sample'],
                    'seizure_id': metadata[i]['seizure_id']
                }
                predictions.append(res)
    return predictions

# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Generalized seizure detection training')
    parser.add_argument('--train', required=True, help='Comma-separated subject IDs for training (e.g., chb01,chb02)')
    parser.add_argument('--test', default=None, help='Comma-separated subject IDs for testing. If omitted, uses remaining subjects.')
    parser.add_argument('--epochs', type=int, default=EPOCHS_DEFAULT)
    parser.add_argument('--lr', type=float, default=LR_DEFAULT)
    parser.add_argument('--batch', type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument('--ratio', type=float, default=1.0, help='Interictal-to-ictal ratio in each training batch (default 1.0)')
    parser.add_argument('--alpha', type=float, default=0.25, help='Focal loss alpha (balance factor)')
    parser.add_argument('--gamma', type=float, default=2.0, help='Focal loss gamma (focusing parameter)')
    args = parser.parse_args()

    train_subjects = [s.strip() for s in args.train.split(',') if s.strip()]
    test_subjects = ([s.strip() for s in args.test.split(',') if s.strip()] if args.test else
                      [s for s in SUBJECTS_ALL if s not in train_subjects])

    print(f"Training subjects: {train_subjects}")
    print(f"Testing  subjects: {test_subjects}\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    processor = build_processor()

    # --------------------------------- Load training data --------------------
    train_ictal, train_interictal = [], []
    for sid in train_subjects:
        ictal, interictal, _ = processor.load_subject_data(sid, for_training=True)
        train_ictal.extend(ictal)
        train_interictal.extend(interictal)
    print(f"Total training windows – Ictal: {len(train_ictal)}, Interictal: {len(train_interictal)}")

    # --------------------------------- Train model ---------------------------
    model = StackedCNN1D(n_channels=23, n_classes=2).to(device)
    train_model(model, device, train_ictal, train_interictal, epochs=args.epochs, lr=args.lr, batch_size=args.batch, interictal_ratio=args.ratio, alpha=args.alpha, gamma=args.gamma)

    # Save the trained model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_name = 'generalized_' + '_'.join(train_subjects) + '.pth'
    model_path = os.path.join(MODELS_DIR, model_name)
    torch.save(model.state_dict(), model_path)
    print(f"\n💾 Model saved to {model_path}\n")

    # --------------------------------- Prepare test data ---------------------
    test_data = []
    for sid in test_subjects:
        ictal_t, interictal_t, _ = processor.load_subject_data(sid, for_training=False)
        test_data.extend(ictal_t + interictal_t)
    print(f"Total test windows: {len(test_data)}")

    # --------------------------------- Evaluate ------------------------------
    predictions = evaluate_model(model, device, test_data, batch_size=args.batch)

    # Segment metrics
    from sklearn.metrics import confusion_matrix, classification_report
    y_true = [p['true_label'] for p in predictions]
    y_pred = [p['pred_label'] for p in predictions]
    cm = confusion_matrix(y_true, y_pred)
    if len(cm.ravel()) == 4:
        tn, fp, fn, tp = cm.ravel()
        seg_sens = 100 * tp / (tp + fn) if (tp + fn) else 0
        seg_spec = 100 * tn / (tn + fp) if (tn + fp) else 0
        seg_acc = 100 * (tp + tn) / (tp + tn + fp + fn)
        print("\nSegment-based Metrics:")
        print(f"   Accuracy:    {seg_acc:.2f}%")
        print(f"   Sensitivity: {seg_sens:.2f}% (Seizure segments)")
        print(f"   Specificity: {seg_spec:.2f}% (Normal segments)")
    print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=['Normal', 'Seizure'], zero_division=0))

    # Event metrics
    preds_by_file = defaultdict(list)
    for p in predictions:
        preds_by_file[p['file']].append(p)
    sens_e, fdr_e, lat_e, det_e, tot_e = calculate_event_metrics(preds_by_file, L=L_PARAM)
    print("\nEvent-based Metrics (L=3):")
    print(f"   Sensitivity: {sens_e:.2f}% ({det_e}/{tot_e} seizures detected)")
    print(f"   FDR: {fdr_e:.2f} / hour")
    print(f"   Mean Latency: {lat_e:.2f} seconds")

if __name__ == '__main__':
    main() 