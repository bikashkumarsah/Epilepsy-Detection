# file: pretrain_contrastive.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
from torchvision import transforms

from model import ContrastiveSSLModel
from data_processing import CHBMITDataProcessor
from dataset import WindowIterableDataset
# We need the helper functions, let's put them in a utils.py or define them here
from utils import normalize_window, create_spectrogram

# Define a simple augmentation transform for spectrograms
data_transforms = transforms.Compose([
    transforms.RandomResizedCrop(size=(65, 17), scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
])

def contrastive_collate_fn(batch):
    """Creates two augmented views of each sample for contrastive learning."""
    windows = [normalize_window(item[0]) for item in batch]
    spectrograms = torch.stack([create_spectrogram(w) for w in windows])
    
    view1 = data_transforms(spectrograms)
    view2 = data_transforms(spectrograms)
    
    return view1, view2

class InfoNCELoss(nn.Module):
    """
    Numerically stable InfoNCE loss for contrastive learning.
    This version uses the Log-Sum-Exp trick via nn.CrossEntropyLoss.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        # z_i and z_j are projections from two views of the same batch
        # They have shape [batch_size, projection_dim]
        
        batch_size = z_i.shape[0]
        device = z_i.device
        
        # Normalize the projections
        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)
        
        # Concatenate all representations
        representations = torch.cat([z_i, z_j], dim=0)
        
        # Calculate the full similarity matrix
        # The logits for CrossEntropyLoss are the similarities
        similarity_matrix = (representations @ representations.T) / self.temperature
        
        # Create the labels for CrossEntropyLoss
        # The positive for sample i (in the first half) is sample i + B (in the second half)
        # And the positive for sample i + B is sample i
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(batch_size)
        ]).to(device)

        # We need to mask out the diagonal which represents self-similarity
        # We can do this by creating a large negative value on the diagonal
        # so it doesn't get picked by softmax.
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)
        
        # The CrossEntropyLoss will now correctly calculate the InfoNCE loss
        loss = self.criterion(similarity_matrix, labels)
        return loss
# --- END OF REPLACEMENT ---

def pretrain_contrastive():
    print("🧠 STAGE 1: CONTRASTIVE PRE-TRAINING (SimCLR-like)")
    print("="*70)

    # --- Config ---
    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    PRETRAINED_ENCODER_SAVE_PATH = 'ssl_contrastive_encoder.pth'
    ALL_PATIENT_IDS = [f'chb{i:02d}' for i in range(1, 25) if os.path.exists(os.path.join(DATA_DIR, f'chb{i:02d}'))]
    EPOCHS, LR, BATCH_SIZE = 100, 1e-3, 256
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- Data ---
    processor = CHBMITDataProcessor(data_dir=DATA_DIR)
    dataset = WindowIterableDataset(ALL_PATIENT_IDS, processor, is_train=True)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=contrastive_collate_fn, num_workers=0)
    
    # --- Model & Training ---
    model = ContrastiveSSLModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = InfoNCELoss(temperature=0.07)

    print("\n🚀 Starting Contrastive Pre-training...")
    STEPS_PER_EPOCH = 500

    for epoch in range(EPOCHS):
        total_loss = 0
        for i, (view1, view2) in enumerate(loader):
            if i >= STEPS_PER_EPOCH: break
            view1, view2 = view1.to(device), view2.to(device)
            
            optimizer.zero_grad()
            proj1, proj2 = model(view1), model(view2)
            loss = criterion(proj1, proj2)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Pre-train Epoch {epoch+1}/{EPOCHS} | Contrastive Loss: {total_loss/STEPS_PER_EPOCH:.4f}")

    torch.save(model.encoder.state_dict(), PRETRAINED_ENCODER_SAVE_PATH)
    print(f"\n✅ Contrastive pre-trained encoder saved to {PRETRAINED_ENCODER_SAVE_PATH}")


if __name__ == "__main__":
    pretrain_contrastive()