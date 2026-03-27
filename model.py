# file: model.py

"""
Defines the Stacked 1D-CNN model architecture as specified in
Wang et al. (2021), "One dimensional convolutional neural networks for seizure
onset detection...", Neurocomputing.
"""

import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.nn.functional as F  # type: ignore

class StackedCNN1D(nn.Module):
    """
    Stacked 1D-CNN faithfully implemented from Wang et al. (2021), Figure 2 & Table 3.

    The model consists of two parallel 1D-CNN blocks with different kernel sizes
    to capture features at multiple temporal scales. The features from these blocks
    are concatenated, globally pooled, and passed to a classifier.
    """
    def __init__(self, n_channels=23, n_classes=2, dropout_rate=0.25):
        """
        Initializes the model layers.

        Args:
            n_channels (int): Number of EEG channels (input features).
            n_classes (int): Number of output classes (2 for seizure/normal).
            dropout_rate (float): Dropout rate for the classifier, mentioned in the paper's
                                  training section.
        """
        super(StackedCNN1D, self).__init__()
        
        # Block 1: Uses smaller kernels (3x3) for fine-grained temporal features.
        # Structure: Conv -> BN -> ReLU -> MaxPool, repeated 3 times with varying filters.
        self.block1 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
            
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1)
        )
        
        # Block 2: Uses larger kernels (5x5) for broader temporal features.
        # Structure is identical to Block 1, only kernel sizes differ.
        self.block2 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
            
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), # Note: Paper says kernel=5, table says 3. Text implies 5.
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
            
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1)
        )
        
        # Global Average Pooling and Classifier as per the paper's diagram.
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),  # 128 (from Block 1) + 128 (from Block 2)
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )
    
    # def forward(self, x):
    #     """
    #     Defines the forward pass of the model.

    #     Args:
    #         x (torch.Tensor): The input EEG data tensor with shape
    #                           (batch_size, n_channels, n_samples).

    #     Returns:
    #         torch.Tensor: The raw logits from the classifier with shape
    #                       (batch_size, n_classes).
    #     """
    #     # Input shape: (batch, channels, 512)
        
    #     # Process input through both parallel blocks
    #     x1 = self.block1(x)  # Output shape: (batch, 128, seq_len_prime)
    #     x2 = self.block2(x)  # Output shape: (batch, 128, seq_len_prime)
    def forward(self, x, return_attention=False):
        """
        Modified forward pass to optionally return feature maps for interpretability.
        """
        # Process through both parallel blocks
        x1 = self.block1(x)
        x2 = self.block2(x)
        
        # --- NEW INTERPRETABILITY CODE ---
        if return_attention:
            # We can use the mean absolute value of the final conv layer's output
            # as a proxy for an "attention" map over the sequence.
            # This shows which parts of the sequence contributed most to the features.
            
            # 1. Temporal Attention (which time steps are important)
            # Take the mean across the feature channels
            attention_1 = torch.mean(torch.abs(x1), dim=1) # Shape: (batch, seq_len')
            attention_2 = torch.mean(torch.abs(x2), dim=1) # Shape: (batch, seq_len')
            combined_attention = (attention_1 + attention_2) / 2
            
            # Normalize to get a probability-like distribution
            attention_weights = F.softmax(combined_attention, dim=1)

            # 2. Channel Importance (which EEG channels are important)
            # This is a bit more complex, we can approximate by looking at the
            # input gradients, but for a simpler method, we'll return the raw feature maps.
            
            feature_maps = {
                'block1_features': x1.detach().cpu(),
                'block2_features': x2.detach().cpu(),
                'attention_weights': attention_weights.detach().cpu()
            }
        
        # Concatenate features from both blocks along the channel dimension
        x_concat = torch.cat([x1, x2], dim=1) # Shape: (batch, 256, seq_len_prime)
        
        # Apply Global Average Pooling
        x_pooled = self.global_avg_pool(x_concat).squeeze(-1) # Shape: (batch, 256)
        
        # Pass through the final classifier
        output = self.classifier(x_pooled) # Shape: (batch, 2)
        if return_attention:
            return output, feature_maps 
        
        return output