"""
Model definition for patient-specific EEG seizure detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StackedCNN1D(nn.Module):
    """
    Dual-branch 1D CNN that captures EEG patterns at multiple temporal scales.
    """

    def __init__(self, n_channels=23, n_classes=2, dropout_rate=0.25):
        super().__init__()

        self.block1 = self._build_feature_block(n_channels, first_kernel=3, second_kernel=3)
        self.block2 = self._build_feature_block(n_channels, first_kernel=5, second_kernel=5)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    @staticmethod
    def _build_feature_block(n_channels, first_kernel, second_kernel):
        first_padding = first_kernel // 2
        second_padding = second_kernel // 2

        return nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=first_kernel, stride=2, padding=first_padding),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
            nn.Conv1d(32, 64, kernel_size=second_kernel, stride=2, padding=second_padding),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
        )

    @staticmethod
    def _compute_attention_weights(block1_features, block2_features):
        attention_1 = torch.mean(torch.abs(block1_features), dim=1)
        attention_2 = torch.mean(torch.abs(block2_features), dim=1)
        combined_attention = (attention_1 + attention_2) / 2
        return F.softmax(combined_attention, dim=1)

    def forward(self, x, return_attention=False):
        """Run inference and optionally return temporal attention weights."""
        block1_features = self.block1(x)
        block2_features = self.block2(x)

        x_concat = torch.cat([block1_features, block2_features], dim=1)
        x_pooled = self.global_avg_pool(x_concat).squeeze(-1)
        logits = self.classifier(x_pooled)

        if not return_attention:
            return logits

        attention_weights = self._compute_attention_weights(block1_features, block2_features)
        feature_maps = {"attention_weights": attention_weights.detach().cpu()}
        return logits, feature_maps
