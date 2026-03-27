# file: analysis.py

"""
Contains advanced tools for interpretability and whole-file analysis.
These features go beyond the scope of the Wang et al. (2021) paper but provide
powerful methods for understanding model behavior.
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import seaborn as sns
import os
from collections import defaultdict

plt.style.use('default')

class EEGInterpretabilityEngine:
    """
    Analyzes a single EEG window to explain the model's decision.
    """
    def __init__(self, model, device, sampling_rate=256):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.sampling_rate = sampling_rate
        # Standard CHB-MIT channel names
        self.channel_names = [
            'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
            'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
            'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8', 'T8-P8'
        ][:23] # Ensure list has 23 channels

    def analyze_single_window(self, eeg_window, eeg_metadata):
        """
        Performs a comprehensive analysis of a single 2-second EEG window.

        Args:
            eeg_window (np.ndarray): The EEG data for one window (23 x 512).
            eeg_metadata (dict): Metadata associated with the window.

        Returns:
            dict: A dictionary containing the full analysis report.
        """
        eeg_tensor = torch.FloatTensor(eeg_window).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output, feature_maps = self.model(eeg_tensor, return_attention=True)
            probabilities = F.softmax(output, dim=1).squeeze()
            prediction = torch.argmax(probabilities).item()
        
        attention_weights = feature_maps['attention_weights'].squeeze().numpy()
        
        # The model downsamples the sequence. We need to create a new time axis
        # that matches the length of the attention map.
        downsampled_len = attention_weights.shape[0]
        time_axis = np.linspace(0, 2.0, downsampled_len)
        
        report = {
            'metadata': eeg_metadata,
            'prediction': 'Seizure' if prediction == 1 else 'Normal',
            'confidence': probabilities[prediction].item() * 100,
            'attention': attention_weights,
            'time_axis': time_axis
        }
        return report
        
    def create_visualization(self, analysis_report, save_path=None):
        """
        Creates and saves a visualization of the analysis report.
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [1, 2]})
        
        pred = analysis_report['prediction']
        conf = analysis_report['confidence']
        meta = analysis_report['metadata']
        
        fig.suptitle(f"Interpretability Analysis for {meta.get('file', 'N/A')} at {meta.get('start_sample', 0)/self.sampling_rate:.1f}s\n"
                     f"Prediction: {pred} (Confidence: {conf:.1f}%) | True Label: {'Seizure' if meta.get('label')==1 else 'Normal'}", 
                     fontsize=14, weight='bold')

        # Plot 1: Temporal Attention
        ax1.plot(analysis_report['time_axis'], analysis_report['attention'], 'r-', label='Model Attention')
        ax1.fill_between(analysis_report['time_axis'], analysis_report['attention'], color='red', alpha=0.3)
        ax1.set_title('Temporal Attention: Which parts of the 2s window were most important?')
        ax1.set_xlabel('Time within window (seconds)')
        ax1.set_ylabel('Attention Weight')
        ax1.grid(True, alpha=0.4)
        ax1.legend()

        # Plot 2: Raw EEG with Attention Overlay
        # Find the most "attentive" channel
        eeg_window = meta['window'] # We need to pass the window in the metadata
        channel_activity = np.mean(np.abs(eeg_window), axis=1)
        most_active_channel_idx = np.argmax(channel_activity)
        
        time_axis_full = np.linspace(0, 2.0, eeg_window.shape[1])
        ax2.plot(time_axis_full, eeg_window[most_active_channel_idx, :], 'b-', label=f'Raw EEG (Channel: {self.channel_names[most_active_channel_idx]})')
        
        # Create a second y-axis for attention
        ax2_twin = ax2.twinx()
        # Upsample attention to match raw EEG length for visualization
        attention_upsampled = np.interp(time_axis_full, analysis_report['time_axis'], analysis_report['attention'])
        ax2_twin.fill_between(time_axis_full, attention_upsampled, color='red', alpha=0.3, label='Attention Overlay')

        ax2.set_title(f'Raw EEG Signal from Most Active Channel')
        ax2.set_xlabel('Time within window (seconds)')
        ax2.set_ylabel('EEG Amplitude (uV)', color='blue')
        ax2_twin.set_ylabel('Attention Weight', color='red')
        ax2.grid(True, alpha=0.4)
        fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.9))
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
            print(f"   📊 Saved interpretability plot to {save_path}")
        plt.close()


class WholeFileAnalyzer:
    """
    Analyzes an entire EDF file window-by-window to create a timeline of predictions.
    """
    def __init__(self, model, processor, device):
        self.model = model.to(device)
        self.model.eval()
        self.processor = processor
        self.device = device

    def analyze_file(self, subject_id, file_name, save_dir='analysis_results'):
        """
        Processes a full EDF file and generates a prediction timeline and visualization.
        """
        print(f"\n🔍 Analyzing whole file: {file_name} for subject {subject_id}...")
        
        # 1. Load the complete file and its metadata
        subject_dir = os.path.join(self.processor.data_dir, subject_id)
        file_path = os.path.join(subject_dir, file_name)
        
        eeg_data, _ = self.processor.load_edf_file(file_path)
        if eeg_data is None:
            return

        seizures_info = self.processor.load_subject_summary(subject_dir)
        seizures_in_file = [s for s in seizures_info if s['file'] == file_name]

        # 2. Create non-overlapping windows for the entire file
        # We pass for_training=False to avoid augmentation
        ictal_windows, interictal_windows = self.processor.create_windows(
            eeg_data, seizures_in_file, file_name, subject_id, for_training=False
        )
        all_windows_data = sorted(ictal_windows + interictal_windows, key=lambda x: x[1]['start_sample'])

        # 3. Perform inference on all windows
        predictions = []
        confidences = []
        times = []
        true_labels = []

        with torch.no_grad():
            for window, meta in all_windows_data:
                eeg_tensor = torch.FloatTensor(window).unsqueeze(0).to(self.device)
                output = self.model(eeg_tensor)
                prob = F.softmax(output, dim=1).squeeze()
                pred_label = torch.argmax(prob).item()
                
                predictions.append(pred_label)
                confidences.append(prob[1].item()) # Confidence in 'Seizure' class
                times.append(meta['start_sample'] / self.processor.sampling_rate)
                true_labels.append(meta['label'])
        
        # 4. Create visualization
        self.create_timeline_visualization(
            times, predictions, confidences, true_labels, seizures_in_file,
            eeg_data.shape[1] / self.processor.sampling_rate,
            file_name, save_dir
        )

    def create_timeline_visualization(self, times, preds, confs, true_labels, seizures, duration, fname, save_dir):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
        fig.suptitle(f"Whole File Analysis: {fname}", fontsize=16, weight='bold')

        # Plot 1: True Seizures vs. Model Predictions
        ax1.plot(times, true_labels, 'g-', label='Ground Truth (1=Seizure)', alpha=0.7)
        ax1.plot(times, preds, 'r.', label='Model Prediction (1=Seizure)', markersize=4)
        ax1.set_title('Seizure Detection Timeline')
        ax1.set_ylabel('Label')
        ax1.set_ylim(-0.1, 1.1)
        ax1.legend()
        ax1.grid(True, alpha=0.4)

        # Plot 2: Model Confidence
        ax2.plot(times, confs, 'b-', label='Seizure Confidence')
        ax2.fill_between(times, confs, color='blue', alpha=0.2)
        ax2.set_title('Model Confidence for "Seizure" Class')
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Confidence')
        ax2.set_ylim(-0.1, 1.1)
        ax2.legend()
        ax2.grid(True, alpha=0.4)
        
        # Add shaded regions for true seizures on both plots
        for seizure in seizures:
            ax1.axvspan(seizure['start_time'], seizure['end_time'], color='orange', alpha=0.3, zorder=0)
            ax2.axvspan(seizure['start_time'], seizure['end_time'], color='orange', alpha=0.3, zorder=0)

        save_path = os.path.join(save_dir, f"{os.path.splitext(fname)[0]}_timeline.png")
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path)
        print(f"   📊 Saved whole-file timeline to {save_path}")
        plt.close()