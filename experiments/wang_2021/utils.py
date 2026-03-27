# file: utils.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    """The Focal Loss function for handling class imbalance."""
    def __init__(self, alpha=0.5, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        
        # Manually create alpha_t tensor
        alpha_t = torch.ones_like(targets, dtype=torch.float)
        alpha_t[targets == 1] = 1 - self.alpha
        alpha_t[targets == 0] = self.alpha
        
        F_loss = alpha_t * (1 - pt)**self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

def normalize_window(window):
    """Applies per-channel Z-score normalization to a single window."""
    if isinstance(window, torch.Tensor):
        window = window.numpy()
    mean, std = window.mean(axis=1, keepdims=True), window.std(axis=1, keepdims=True)
    return ((window - mean) / (std + 1e-6)).astype(np.float32, copy=False)

def create_spectrogram(window):
    """Converts a window of shape (channels, samples) to a spectrogram."""
    if not isinstance(window, torch.Tensor):
        window = torch.from_numpy(window).float()
    
    n_fft, hop_length = 128, 32
    win = torch.hann_window(n_fft, device=window.device)
    
    # Apply STFT to each channel independently
    channel_spectrograms = [
        torch.stft(
            channel_signal, 
            n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
            window=win, return_complex=True, normalized=True
        ) 
        for channel_signal in window
    ]
    
    spectrogram = torch.stack(channel_spectrograms)
    # Return log magnitude (dB scale)
    return 20 * torch.log10(spectrogram.abs() + 1e-6)