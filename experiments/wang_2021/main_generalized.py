# file: main_generalized.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import os
import random
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Import our custom modules
from model import DANN_Model
from data_processing import CHBMITDataProcessor
from dataset import EEGDataset

# ==================================================================
# FOCAL LOSS & HELPER FUNCTIONS
# ==================================================================
class FocalLoss(nn.Module):
    """Focal loss with class-specific alpha (list/tuple with length = n_classes)."""
    def __init__(self, alpha=(0.95, 0.05), gamma=2.0, reduction='mean'):
        super().__init__()
        # register as buffer so it moves with .to(device)
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: logits, (batch, n_classes); targets: (batch,)
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)  # prob of the true class
        alpha = self.alpha
        if alpha.device != targets.device:
            alpha = alpha.to(targets.device)
        at = alpha[targets]
        loss = at * (1 - pt) ** self.gamma * ce
        return loss.mean() if self.reduction == 'mean' else loss

def normalize_window(window):
    if isinstance(window, torch.Tensor): window = window.numpy()
    mean, std = window.mean(axis=1, keepdims=True), window.std(axis=1, keepdims=True)
    return ((window - mean) / (std + 1e-6)).astype(np.float32, copy=False)

def create_spectrogram(window):
    window = torch.from_numpy(window).float()
    win = torch.hann_window(128, device=window.device)
    channel_spectrograms = [torch.stft(window[i, :], n_fft=128, hop_length=32, win_length=128, window=win, return_complex=True, normalized=True) for i in range(window.shape[0])]
    spectrogram = torch.stack(channel_spectrograms)
    return 20 * torch.log10(spectrogram.abs() + 1e-6)

def main_generalized():
    print("🧠 GENERALIZED TRAINING (DANN - Domain Adversarial Neural Network)")
    print("="*70)

    # --- 1. CONFIGURATION ---
    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    MODEL_SAVE_PATH = 'generalized_model_dann.pth'
    
    ALL_PATIENT_IDS = [f'chb{i:02d}' for i in range(1, 25) if os.path.exists(os.path.join(DATA_DIR, f'chb{i:02d}'))]
    random.seed(1)
    random.shuffle(ALL_PATIENT_IDS)
    TRAIN_PATIENTS, VAL_PATIENTS, TEST_PATIENTS = ALL_PATIENT_IDS[:18], ALL_PATIENT_IDS[18:21], ALL_PATIENT_IDS[21:]
    
    print(f"Training Patients: {TRAIN_PATIENTS}")
    print(f"Validation Patients: {VAL_PATIENTS}")
    print(f"Test Patients: {TEST_PATIENTS}")
    
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 32
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")

    # --- 2. DATA LOADING & PREPARATION ---
    processor = CHBMITDataProcessor(data_dir=DATA_DIR, overlap_ictal=0.8)
    def load_data_for_patients(patient_list):
        all_data = []
        for patient_id in patient_list:
            ictal, interictal = processor.load_subject_data_chunked(patient_id)
            all_data.extend(ictal)
            all_data.extend(interictal)
        return all_data

    print("\nLoading Training Data...")
    train_data = load_data_for_patients(TRAIN_PATIENTS)
    train_dataset = EEGDataset(train_data)
    
    print("\nLoading Validation/Test Data...")
    val_data = load_data_for_patients(VAL_PATIENTS)
    val_dataset = EEGDataset(val_data)
    test_data = load_data_for_patients(TEST_PATIENTS)
    test_dataset = EEGDataset(test_data)

    def custom_collate_fn_dann(batch):
        windows = [item[0] for item in batch]
        labels = [item[1]['label'] for item in batch]
        patient_to_idx = {pid: i for i, pid in enumerate(TRAIN_PATIENTS)}
        domain_labels = [patient_to_idx.get(item[1]['subject'], -1) for item in batch]
        
        spectrograms = [create_spectrogram(normalize_window(w)) for w in windows]
        
        spectrogram_batch = torch.stack(spectrograms)
        labels_batch = torch.tensor(labels, dtype=torch.long)
        domain_labels_batch = torch.tensor(domain_labels, dtype=torch.long)
        return spectrogram_batch, labels_batch, domain_labels_batch

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate_fn_dann, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_dann, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_dann, num_workers=0)
    
    # --- 3. MODEL TRAINING ---
    print("\n🏗️  Using DANN Model")
    model = DANN_Model(n_patients=len(TRAIN_PATIENTS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=5)
 
    # ---- compute class-balanced alpha for focal loss ----
    all_train_labels = [meta['label'] for _, meta in train_dataset.data]
    counts = np.bincount(all_train_labels, minlength=2)
    total = counts.sum()
    alpha_vals = (counts[0] / total, counts[1] / total)  # (normal, seizure)
    label_criterion = FocalLoss(alpha=alpha_vals, gamma=2.0)
    domain_criterion = nn.CrossEntropyLoss()
    print(f"\n🚀 Starting DANN Training...")
    
    patience, patience_counter = 15, 0
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss, total_label_loss, total_domain_loss = 0, 0, 0
        
        for i, (spectrograms, labels, domains) in enumerate(train_loader): # 'i' is now defined
            spectrograms, labels, domains = spectrograms.to(device), labels.to(device), domains.to(device)
            optimizer.zero_grad()
            
            p = float(i + epoch * len(train_loader)) / (EPOCHS * len(train_loader))
            lambda_val = 2. / (1. + np.exp(-10 * p)) - 1
            
            label_output, domain_output = model(spectrograms, lambda_val)
            
            # Filter out samples that are not from the training domains (e.g., from validation set)
            valid_domain_indices = domains != -1
            if not valid_domain_indices.any(): continue # Skip batch if no training domains present
                
            loss_label = label_criterion(label_output, labels)
            loss_domain = domain_criterion(domain_output[valid_domain_indices], domains[valid_domain_indices])
            
            loss = loss_label + lambda_val * loss_domain
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_label_loss += loss_label.item()
            total_domain_loss += loss_domain.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for spectrograms, labels, _ in val_loader:
                spectrograms, labels = spectrograms.to(device), labels.to(device)
                label_output, _ = model(spectrograms) # Correctly get just label output
                loss = label_criterion(label_output, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1}/{EPOCHS} | Total Loss: {total_loss/len(train_loader):.4f} | Label Loss: {total_label_loss/len(train_loader):.4f} | Domain Loss: {total_domain_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"   ✅ New best model saved to {MODEL_SAVE_PATH} (Val Loss: {avg_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"   Val loss did not improve. Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"   🛑 Early stopping triggered at epoch {epoch+1}.")
            break
            
    # --- 4. FINAL EVALUATION ---
    print("\n" + "="*70)
    print(f"📊 FINAL EVALUATION ON UNSEEN PATIENTS")
    print("="*70)

    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()
    
    print("Finding optimal decision threshold on validation set...")
    val_probs, val_labels = [], []
    with torch.no_grad():
        for spectrograms, labels, _ in val_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            label_output, _ = model(spectrograms) # Correctly get just label output
            probs = F.softmax(label_output, dim=1)[:, 1]
            val_probs.extend(probs.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    thresholds, f1_scores = np.arange(0.1, 0.9, 0.01), []
    if len(np.unique(val_labels)) > 1:
        for t in thresholds:
            preds = (np.array(val_probs) >= t).astype(int)
            f1_scores.append(f1_score(val_labels, preds))
        best_threshold = thresholds[np.argmax(f1_scores)]
    else:
        best_threshold = 0.5
    print(f"   ✅ Best F1-score threshold found: {best_threshold:.2f}")

    print("\nEvaluating on test set with optimal threshold...")
    all_preds_optimized, all_labels = [], []
    with torch.no_grad():
        for spectrograms, labels, _ in test_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            label_output, _ = model(spectrograms) # Correctly get just label output
            probs = F.softmax(label_output, dim=1)[:, 1]
            predicted = (probs >= best_threshold).int()
            all_preds_optimized.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report (on unseen patients with optimized threshold):")
    print(classification_report(all_labels, all_preds_optimized, target_names=['Normal', 'Seizure'], zero_division=0))

if __name__ == "__main__":
    main_generalized()