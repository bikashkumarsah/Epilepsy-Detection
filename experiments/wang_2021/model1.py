# file: model.py

"""
Defines the final DANN (Domain-Adversarial Neural Network) model architecture
for generalized seizure detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

# ==================================================================
# 1. GRADIENT REVERSAL LAYER (Core of DANN)
# ==================================================================
class GradientReversalFunction(Function):
    """
    A custom autograd Function for the Gradient Reversal Layer (GRL).
    On the forward pass, it's an identity function.
    On the backward pass, it reverses the gradient by multiplying with -lambda.
    """
    @staticmethod
    def forward(ctx, x, lambda_val):
        # Store lambda for the backward pass
        ctx.lambda_val = lambda_val
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Reverse and scale the gradient
        return (grad_output.neg() * ctx.lambda_val), None

# ==================================================================
# 2. FEATURE EXTRACTOR (The "Body" of the model)
# ==================================================================
class SpectrogramFeatureExtractor(nn.Module):
    """
    This is the powerful feature extractor that processes spectrograms.
    It combines a 2D CNN with an LSTM and an Attention mechanism.
    Its job is to convert a raw spectrogram into a high-level feature vector.
    """
    def __init__(self, output_feature_size=128, lstm_hidden_size=128, dropout_rate=0.5):
        super(SpectrogramFeatureExtractor, self).__init__()
        
        # --- 2a. CNN Part to process the "image" ---
        self.cnn = nn.Sequential(
            nn.Conv2d(23, 64, kernel_size=(3, 3), padding='same'),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)), # Pool frequency, keep time dimension
            
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding='same'),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        
        # After CNN, collapse the frequency dimension to get a feature vector per time step
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        cnn_output_features = 128
        
        # --- 2b. LSTM Part to process the sequence of features ---
        self.lstm = nn.LSTM(
            input_size=cnn_output_features,
            hidden_size=lstm_hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate
        )
        
        lstm_output_size = lstm_hidden_size * 2
        
        # --- 2c. Attention Part to focus on important time steps ---
        self.attention_layer = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # --- 2d. Final Projection to create the desired feature vector ---
        self.final_projection = nn.Linear(lstm_output_size, output_feature_size)

    def forward(self, x):
        # x shape: (batch, channels, freq_bins, time_steps)
        
        # Pass through CNN
        x = self.cnn(x)
        x = self.adaptive_pool(x).squeeze(2)
        
        # Reshape for LSTM: (batch, time_steps, features)
        lstm_input = x.permute(0, 2, 1)
        
        # Pass through LSTM
        self.lstm.flatten_parameters()
        lstm_outputs, _ = self.lstm(lstm_input)
        
        # Apply Attention
        attention_weights = self.attention_layer(lstm_outputs)
        attention_scores = F.softmax(attention_weights.squeeze(-1), dim=1).unsqueeze(-1)
        
        # Create context vector
        attended_outputs = lstm_outputs * attention_scores
        context_vector = torch.sum(attended_outputs, dim=1)
        
        # Project to the final feature size
        features = self.final_projection(context_vector)
        return features

# ==================================================================
# 3. DANN MODEL (The final, complete architecture)
# ==================================================================
class DANN_Model(nn.Module):
    """
    The complete Domain-Adversarial Neural Network.
    It combines the feature extractor, a label classifier, and a domain classifier.
    """
    def __init__(self, n_patients, feature_size=128, dropout_rate=0.5):
        super(DANN_Model, self).__init__()
        
        # 1. Feature Extractor (G_f)
        self.feature_extractor = SpectrogramFeatureExtractor(output_feature_size=feature_size)
        
        # 2. Label Classifier (G_y)
        self.label_classifier = nn.Sequential(
            nn.Linear(feature_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 2) # 2 classes: Normal/Seizure
        )
        
        # 3. Domain Classifier (G_d)
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, n_patients) # n_patients classes
        )

    def forward(self, x, lambda_val=1.0):
        # 1. Extract features from the input
        features = self.feature_extractor(x)
        
        # 2. Predict the label (seizure/normal) from the features
        label_output = self.label_classifier(features)
        
        # 3. Reverse the gradient and predict the domain (patient) from the features
        reversed_features = GradientReversalFunction.apply(features, lambda_val)
        domain_output = self.domain_classifier(reversed_features)
        
        return label_output, domain_output
    
class MaskedAutoencoder(nn.Module):
    """
        An autoencoder for self-supervised pre-training on spectrograms.
        It has two main parts:
        1. An Encoder: Learns to create a compact feature representation from a spectrogram.
        This is the part we keep and fine-tune.
        2. A Decoder: Learns to reconstruct the original spectrogram from the features.
        This part is discarded after pre-training.
    """
    def __init__(self, n_channels=23, feature_dim=256, decoder_depth=2, decoder_embed_dim=128):
        super().__init__()

        # --- 1. The ENCODER ---
        # A simple but effective 2D CNN to process the spectrogram
        self.encoder = nn.Sequential(
            nn.Conv2d(n_channels, 64, kernel_size=3, padding=1, stride=(2, 2)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=(2, 2)),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, feature_dim, kernel_size=3, padding=1, stride=(2, 2)),
            nn.AdaptiveAvgPool2d(1) # Pool to a single vector of size [feature_dim]
        )

        # --- 2. The DECODER ---
        # A simple MLP to reconstruct the flattened spectrogram
        # The output size must match the flattened input size.
        # Spectrogram size: (channels, freq, time) -> (23, 65, 17)
        # Flattened size = 23 * 65 * 17 = 25435
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, decoder_embed_dim),
            nn.GELU(),
            nn.Linear(decoder_embed_dim, 23 * 65 * 17)
        )

    def forward(self, x):
        # Full autoencoder pass for pre-training
        features = self.encoder(x).flatten(1)
        reconstruction = self.decoder(features)
        return reconstruction

    def encode(self, x):
        """Helper function to get features after pre-training."""
        return self.encoder(x).flatten(1)