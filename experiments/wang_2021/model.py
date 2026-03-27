# file: model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import os

# ==================================================================
# 1. ENCODER (The core component we will pre-train)
# ==================================================================
class SpectrogramEncoder(nn.Module):
    """The core feature extractor for spectrograms."""
    def __init__(self, feature_dim=256):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(23, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2)
        )
        # This is the last block we will fine-tune
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(128, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x.flatten(1)

# ==================================================================
# 2. SSL MODEL (For Contrastive Pre-training)
# ==================================================================
class ContrastiveSSLModel(nn.Module):
    """
    A model for SimCLR-like contrastive pre-training.
    It consists of the encoder followed by a small "projection head".
    """
    def __init__(self, feature_dim=256, projection_dim=128):
        super().__init__()
        self.encoder = SpectrogramEncoder(feature_dim=feature_dim)
        # The projection head is only used during pre-training
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        )
        
    def forward(self, x):
        features = self.encoder(x)
        projections = self.projection_head(features)
        return projections

# ==================================================================
# 3. GRL and DANN MODEL (For the final training stage)
# ==================================================================
class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output.neg() * ctx.lambda_val), None

class FinalDANNModel(nn.Module):
    """
    The final model that uses a pre-trained encoder within a DANN architecture.
    """
    def __init__(self, pretrained_encoder_path, n_patients, feature_dim=256, dropout_rate=0.5):
        super().__init__()
        
        # 1. Load the pre-trained encoder
        self.feature_extractor = SpectrogramEncoder(feature_dim=feature_dim)
        if os.path.exists(pretrained_encoder_path):
            self.feature_extractor.load_state_dict(torch.load(pretrained_encoder_path))
            print("✅ Pre-trained encoder loaded successfully.")
        else:
            print("⚠️ Pre-trained encoder not found. Training from scratch.")

        # 2. Label Classifier
        self.label_classifier = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 2)
        )
        
        # 3. Domain Classifier
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, n_patients)
        )

    def forward(self, x, lambda_val=1.0):
        features = self.feature_extractor(x)
        label_output = self.label_classifier(features)
        reversed_features = GradientReversalFunction.apply(features, lambda_val)
        domain_output = self.domain_classifier(reversed_features)
        return label_output, domain_output