# file: train_final_dann.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import os
import random
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import FinalDANNModel
from data_processing import CHBMITDataProcessor
from dataset import EEGDataset
# We need to import the helper functions again
from utils import normalize_window, create_spectrogram, FocalLoss

def train_dann_phase(model, train_loader, val_loader, optimizer, scheduler, criterion_label, criterion_domain, epochs, phase_name, device, patience=10):
    """A helper function to run one phase of DANN training."""
    print(f"\n--- Starting DANN Training: {phase_name} ---")
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        # Ensure correct parts of the model are trainable
        for name, param in model.named_parameters():
            if 'label_classifier' in name or 'domain_classifier' in name:
                param.requires_grad = True
            elif 'feature_extractor.conv_block3' in name and "Phase 2" in phase_name:
                param.requires_grad = True

        total_loss, total_label_loss, total_domain_loss = 0, 0, 0
        num_batches = len(train_loader)

        for i, (spectrograms, labels, domains) in enumerate(train_loader):
            spectrograms, labels, domains = spectrograms.to(device), labels.to(device), domains.to(device)
            optimizer.zero_grad()
            
            p = float(i + epoch * num_batches) / (epochs * num_batches)
            lambda_val = 2. / (1. + np.exp(-10 * p)) - 1
            
            label_output, domain_output = model(spectrograms, lambda_val)
            
            valid_domain_indices = domains != -1
            
            loss_label = criterion_label(label_output, labels)
            loss_domain = torch.tensor(0.0, device=device)
            if valid_domain_indices.any():
                loss_domain = criterion_domain(domain_output[valid_domain_indices], domains[valid_domain_indices])
            
            loss = loss_label + loss_domain
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_label_loss += loss_label.item()
            total_domain_loss += loss_domain.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for spectrograms, labels, _ in val_loader:
                spectrograms, labels = spectrograms.to(device), labels.to(device)
                label_output, _ = model(spectrograms)
                loss = criterion_label(label_output, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} [{phase_name}] | Label Loss: {total_label_loss/num_batches:.4f} | Domain Loss: {total_domain_loss/num_batches:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Always save the best model regardless of phase
            torch.save(model.state_dict(), 'final_dann_ssl_model.pth')
            print(f"   ✅ New best model saved (Val Loss: {avg_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"   Val loss did not improve. Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"   🛑 Early stopping triggered for {phase_name}.")
            break
    return model


def train_final_dann():
    print("🧠 FINAL STAGE: DANN FINE-TUNING WITH PRE-TRAINED ENCODER")
    print("="*70)

    # --- 1. CONFIGURATION ---
    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    PRETRAINED_ENCODER_PATH = 'ssl_contrastive_encoder.pth'
    FINAL_MODEL_SAVE_PATH = 'final_dann_ssl_model.pth'
    
    ALL_PATIENT_IDS = [f'chb{i:02d}' for i in range(1, 25) if os.path.exists(os.path.join(DATA_DIR, f'chb{i:02d}'))]
    random.seed(1)
    random.shuffle(ALL_PATIENT_IDS)
    TRAIN_PATIENTS, VAL_PATIENTS, TEST_PATIENTS = ALL_PATIENT_IDS[:18], ALL_PATIENT_IDS[18:21], ALL_PATIENT_IDS[21:]
    
    BATCH_SIZE = 64
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")

    if not os.path.exists(PRETRAINED_ENCODER_PATH):
        print(f"❌ Pre-trained encoder not found at {PRETRAINED_ENCODER_PATH}. Run pretrain_contrastive.py first.")
        return

    # --- 2. DATA LOADING ---
    processor = CHBMITDataProcessor(data_dir=DATA_DIR)
    def load_data_for_patients(patient_list):
        all_data = []
        for patient_id in patient_list:
            ictal, interictal = processor.load_subject_data_chunked(patient_id)
            all_data.extend(ictal); all_data.extend(interictal)
        return all_data

    print("Loading data for all splits...")
    train_data = load_data_for_patients(TRAIN_PATIENTS)
    val_data = load_data_for_patients(VAL_PATIENTS)
    test_data = load_data_for_patients(TEST_PATIENTS)
    
    train_dataset, val_dataset, test_dataset = EEGDataset(train_data), EEGDataset(val_data), EEGDataset(test_data)

    def custom_collate_fn_dann(batch):
        windows = [item[0] for item in batch]
        labels = [item[1]['label'] for item in batch]
        patient_to_idx = {pid: i for i, pid in enumerate(TRAIN_PATIENTS)}
        domain_labels = [patient_to_idx.get(item[1]['subject'], -1) for item in batch]
        spectrograms = [create_spectrogram(normalize_window(w)) for w in windows]
        return torch.stack(spectrograms), torch.tensor(labels, dtype=torch.long), torch.tensor(domain_labels, dtype=torch.long)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate_fn_dann, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_dann, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_dann, num_workers=0)

    # --- 3. MODEL AND TWO-PHASE TRAINING ---
    model = FinalDANNModel(PRETRAINED_ENCODER_PATH, n_patients=len(TRAIN_PATIENTS)).to(device)
    
    # --- Phase 1: Train only the classifier heads ---
    for param in model.feature_extractor.parameters(): param.requires_grad = False
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=3)
    criterion_label = FocalLoss(alpha=0.25, gamma=2)
    criterion_domain = nn.CrossEntropyLoss()

    model = train_dann_phase(model, train_loader, val_loader, optimizer, scheduler, criterion_label, criterion_domain, epochs=15, phase_name="Phase 1: Heads Only", device=device, patience=5)

    # --- Phase 2: Unfreeze last encoder block and train end-to-end ---
    print("\nUnfreezing last encoder block for end-to-end fine-tuning...")
    for param in model.feature_extractor.conv_block3.parameters(): param.requires_grad = True
    
    # Use a much smaller learning rate for fine-tuning the whole system
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)

    model = train_dann_phase(model, train_loader, val_loader, optimizer, scheduler, criterion_label, criterion_domain, epochs=30, phase_name="Phase 2: End-to-End", device=device, patience=7)

    # --- 4. FINAL EVALUATION ---
    print("\n" + "="*70)
    print(f"📊 FINAL EVALUATION ON UNSEEN PATIENTS")
    print(f"   Using best model saved to: {FINAL_MODEL_SAVE_PATH}")
    print("="*70)

    # Load the absolute best model saved during the entire process
    model.load_state_dict(torch.load(FINAL_MODEL_SAVE_PATH))
    model.eval()
    
    # Find optimal threshold on the validation set
    print("Finding optimal decision threshold on validation set...")
    val_probs, val_labels = [], []
    with torch.no_grad():
        for spectrograms, labels, _ in val_loader:
            label_output, _ = model(spectrograms.to(device))
            probs = F.softmax(label_output, dim=1)[:, 1]
            val_probs.extend(probs.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    thresholds = np.arange(0.05, 0.95, 0.01)
    if len(np.unique(val_labels)) > 1:
        f1_scores = [f1_score(val_labels, (np.array(val_probs) >= t).astype(int)) for t in thresholds]
        best_threshold = thresholds[np.argmax(f1_scores)]
    else:
        best_threshold = 0.5
    print(f"   ✅ Best F1-score threshold found: {best_threshold:.2f}")

    # Evaluate on the test set with the optimal threshold
    print("\nEvaluating on test set...")
    all_preds_optimized, all_labels = [], []
    with torch.no_grad():
        for spectrograms, labels, _ in test_loader:
            label_output, _ = model(spectrograms.to(device))
            probs = F.softmax(label_output, dim=1)[:, 1]
            predicted = (probs >= best_threshold).int()
            all_preds_optimized.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nFinal Classification Report (SSL + DANN + Partial Fine-tuning):")
    print(classification_report(all_labels, all_preds_optimized, target_names=['Normal', 'Seizure'], zero_division=0))

if __name__ == "__main__":
    if os.path.exists('ssl_contrastive_encoder.pth'):
        train_final_dann()
    else:
        print("Pre-trained encoder 'ssl_contrastive_encoder.pth' not found.")
        print("Please run 'python pretrain_contrastive.py' first.")