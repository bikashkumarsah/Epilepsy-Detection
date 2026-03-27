# file: pretrain.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import random
import numpy as np

from model import MaskedAutoencoder
from data_processing import CHBMITDataProcessor
from dataset import WindowIterableDataset


def normalize_window(window):
    if isinstance(window, torch.Tensor): window = window.numpy()
    mean, std = window.mean(axis=1, keepdims=True), window.std(axis=1, keepdims=True)
    return ((window - mean) / (std + 1e-6)).astype(np.float32, copy=False)

def create_spectrogram(window):
    window = torch.from_numpy(window).float()
    win = torch.hann_window(128, device=window.device)
    channel_spectrograms = [torch.stft(window[i, :], n_fft=128, hop_length=32, win_length=128, window=win, return_complex=True, normalized=True) for i in range(window.shape[0])]
    spectrogram = torch.stack(channel_spectrograms)
    return 20 * torch.log10(spectrogram.abs() + 1e-6) # Reuse helpers

def custom_collate_fn_pretrain(batch):
    """Collate function for pre-training. No labels needed."""
    windows = [normalize_window(item[0]) for item in batch]
    spectrograms = [create_spectrogram(w) for w in windows]
    return torch.stack(spectrograms)

def random_masking(x, mask_ratio=0.75):
    """
    Applies random masking to a batch of spectrograms.
    x shape: (batch, channels, freq, time)
    """
    # This is a simplified patch-based masking
    mask = torch.ones_like(x)
    batch_size, _, H, W = x.shape
    
    # Calculate patch size and number of patches
    patch_h, patch_w = H // 4, W // 4
    num_patches = (H // patch_h) * (W // patch_w)
    num_mask = int(mask_ratio * num_patches)
    
    # Generate random indices to mask
    mask_indices = torch.rand(batch_size, num_patches).argsort(dim=1)[:, :num_mask]

    # Apply mask
    for i in range(batch_size):
        for idx in mask_indices[i]:
            h_start = (idx // (W // patch_w)) * patch_h
            w_start = (idx % (W // patch_w)) * patch_w
            mask[i, :, h_start:h_start+patch_h, w_start:w_start+patch_w] = 0
            
    x_masked = x * mask
    return x_masked, mask

def pretrain():
    print("🧠 STAGE 1: SELF-SUPERVISED PRE-TRAINING (Masked Autoencoder)")
    print("="*70)

    # --- 1. CONFIGURATION ---
    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    PRETRAINED_MODEL_SAVE_PATH = 'ssl_encoder_pretrained.pth'
    ALL_PATIENT_IDS = [f'chb{i:02d}' for i in range(1, 25) if os.path.exists(os.path.join(DATA_DIR, f'chb{i:02d}'))]
    
    EPOCHS = 50
    LEARNING_RATE = 1e-3
    BATCH_SIZE = 128
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")

    # --- 2. DATASET AND DATALOADER ---
    processor = CHBMITDataProcessor(data_dir=DATA_DIR)
    # We use a dataset that streams ALL data, ignoring seizure/normal labels
    dataset = WindowIterableDataset(ALL_PATIENT_IDS, processor, is_train=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=custom_collate_fn_pretrain, num_workers=0)
    
    # --- 3. MODEL AND TRAINING ---
    model = MaskedAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05)
    criterion = nn.MSELoss()

    print(f"\n🚀 Starting Pre-training on all {len(ALL_PATIENT_IDS)} patients...")
    STEPS_PER_EPOCH = 200 # A smaller number of steps is fine for pre-training

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for i, spectrograms in enumerate(loader):
            if i >= STEPS_PER_EPOCH: break
            
            spectrograms = spectrograms.to(device)
            masked_spectrograms, mask = random_masking(spectrograms)
            
            optimizer.zero_grad()
            reconstruction = model(masked_spectrograms)
            
            # Calculate loss ONLY on the masked patches
            loss = criterion(reconstruction.view(-1), spectrograms.view(-1) * (1 - mask.view(-1)))

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Pre-train Epoch {epoch+1}/{EPOCHS} | Reconstruction Loss: {total_loss/STEPS_PER_EPOCH:.4f}")

    # --- 4. SAVE THE PRE-TRAINED ENCODER ---
    torch.save(model.encoder.state_dict(), PRETRAINED_MODEL_SAVE_PATH)
    print(f"\n✅ Pre-trained encoder saved to {PRETRAINED_MODEL_SAVE_PATH}")


if __name__ == "__main__":
    pretrain()