# file: finetune.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, f1_score
import os
import random
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import MaskedAutoencoder
from data_processing import CHBMITDataProcessor
from dataset import EEGDataset
# ==================================================================
class FocalLoss(nn.Module):
    # This class needs a small correction to handle the alpha tensor
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        # If alpha is a list, convert it to a tensor
        if alpha is not None:
            self.alpha = torch.tensor(alpha)
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        
        # --- THIS IS THE FIX WITHIN FOCAL LOSS ---
        if self.alpha is not None:
            # Move alpha to the same device as the targets
            if self.alpha.device != targets.device:
                self.alpha = self.alpha.to(targets.device)
            # Select the alpha weight for each sample based on its true label
            alpha_t = self.alpha[targets]
            F_loss = alpha_t * (1 - pt)**self.gamma * BCE_loss
        else:
            F_loss = (1 - pt)**self.gamma * BCE_loss
        # --- END OF FIX ---

        if self.reduction == 'mean': return torch.mean(F_loss)
        elif self.reduction == 'sum': return torch.sum(F_loss)
        else: return F_loss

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

def custom_collate_fn_finetune(batch):
    """Collate function for fine-tuning. Creates spectrograms and includes labels."""
    windows = [normalize_window(item[0]) for item in batch]
    labels = [item[1]['label'] for item in batch]
    spectrograms = [create_spectrogram(w) for w in windows]
    return torch.stack(spectrograms), torch.tensor(labels, dtype=torch.long)

class SSL_FineTune_Model(nn.Module):
    """A model for fine-tuning the pre-trained SSL encoder."""
    def __init__(self, pretrained_encoder_path, n_classes=2, feature_dim=256, dropout_rate=0.5):
        super().__init__()
        
        # Load the encoder part of the MaskedAutoencoder
        temp_model = MaskedAutoencoder(feature_dim=feature_dim)
        
        # Load state dict. Make sure the path is correct and pretrain.py has been run.
        if os.path.exists(pretrained_encoder_path):
            temp_model.encoder.load_state_dict(torch.load(pretrained_encoder_path))
        else:
            raise FileNotFoundError(f"Pre-trained model not found at {pretrained_encoder_path}. Run pretrain.py first.")
            
        self.encoder = temp_model.encoder
        
        # Freeze the encoder weights
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        # Create a new classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, n_classes)
        )
        
    def forward(self, x):
        self.encoder.eval() # Keep encoder in eval mode
        with torch.no_grad():
            features = self.encoder(x).flatten(1)
        output = self.classifier(features)
        return output

def finetune():
    print("🧠 STAGE 2: SUPERVISED FINE-TUNING")
    print("="*70)

    # --- 1. CONFIGURATION ---
    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    PRETRAINED_ENCODER_PATH = 'ssl_encoder_pretrained.pth'
    FINETUNED_MODEL_SAVE_PATH = 'ssl_model_finetuned.pth'
    
    ALL_PATIENT_IDS = [f'chb{i:02d}' for i in range(1, 25) if os.path.exists(os.path.join(DATA_DIR, f'chb{i:02d}'))]
    random.seed(1)
    random.shuffle(ALL_PATIENT_IDS)
    TRAIN_PATIENTS, VAL_PATIENTS, TEST_PATIENTS = ALL_PATIENT_IDS[:18], ALL_PATIENT_IDS[18:21], ALL_PATIENT_IDS[21:]
    
    EPOCHS = 50
    LEARNING_RATE = 1e-3
    BATCH_SIZE = 64
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")
    
    # --- 2. DATA LOADING ---
    processor = CHBMITDataProcessor(data_dir=DATA_DIR)
    def load_data_for_patients(patient_list):
        all_data = []
        for patient_id in patient_list:
            ictal, interictal = processor.load_subject_data_chunked(patient_id)
            all_data.extend(ictal); all_data.extend(interictal)
        return all_data

    print("Loading labeled data for fine-tuning...")
    train_data = load_data_for_patients(TRAIN_PATIENTS)
    val_data = load_data_for_patients(VAL_PATIENTS)
    test_data = load_data_for_patients(TEST_PATIENTS)

    train_dataset, val_dataset, test_dataset = EEGDataset(train_data), EEGDataset(val_data), EEGDataset(test_data)

    train_labels = [meta['label'] for _, meta in train_dataset.data]
    class_counts = np.bincount(train_labels)
    sample_weights = 1. / class_counts[train_labels]
    sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=custom_collate_fn_finetune, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_finetune, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn_finetune, num_workers=0)
    
    # --- 3. MODEL AND TRAINING ---
    model = SSL_FineTune_Model(PRETRAINED_ENCODER_PATH).to(device)
    # We only train the parameters of the new classifier head
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.2, patience=5)

    criterion = FocalLoss(alpha=None, gamma=2)

    print("\n🚀 Starting Fine-tuning...")
    
    patience, patience_counter = 15, 0
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train() # Set model to train mode
        # Note: The encoder part is still frozen and in eval mode internally
        train_loss = 0
        for spectrograms, labels in train_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        model.eval() # Set model to evaluation mode
        val_loss = 0
        with torch.no_grad():
            for spectrograms, labels in val_loader:
                spectrograms, labels = spectrograms.to(device), labels.to(device)
                outputs = model(spectrograms)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        scheduler.step(avg_val_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # We save the entire fine-tuned model (encoder + classifier)
            torch.save(model.state_dict(), FINETUNED_MODEL_SAVE_PATH)
            print(f"   ✅ New best model saved to {FINETUNED_MODEL_SAVE_PATH} (Val Loss: {avg_val_loss:.4f})")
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

    model.load_state_dict(torch.load(FINETUNED_MODEL_SAVE_PATH))
    model.eval()
    
    print("Finding optimal decision threshold on validation set...")
    val_probs, val_labels = [], []
    with torch.no_grad():
        for spectrograms, labels in val_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            outputs = model(spectrograms)
            probs = F.softmax(outputs, dim=1)[:, 1]
            val_probs.extend(probs.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    thresholds, f1_scores = np.arange(0.1, 0.9, 0.01), []
    if len(np.unique(val_labels)) > 1:
        f1_scores = [f1_score(val_labels, (np.array(val_probs) >= t).astype(int)) for t in thresholds]
        best_threshold = thresholds[np.argmax(f1_scores)]
    else:
        best_threshold = 0.5
    print(f"   ✅ Best F1-score threshold found: {best_threshold:.2f}")

    print("\nEvaluating on test set with optimal threshold...")
    all_preds_optimized, all_labels = [], []
    with torch.no_grad():
        for spectrograms, labels in test_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            outputs = model(spectrograms)
            probs = F.softmax(outputs, dim=1)[:, 1]
            predicted = (probs >= best_threshold).int()
            all_preds_optimized.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report (on unseen patients with optimized threshold):")
    print(classification_report(all_labels, all_preds_optimized, target_names=['Normal', 'Seizure'], zero_division=0))

if __name__ == "__main__":
    # To run this script, you must have run pretrain.py first
    if os.path.exists('ssl_encoder_pretrained.pth'):
        finetune()
    else:
        print("Pre-trained encoder 'ssl_encoder_pretrained.pth' not found.")
        print("Please run 'python pretrain.py' first.")