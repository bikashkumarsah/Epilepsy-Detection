"""
Interpretability and whole-file analysis helpers for trained seizure models.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

plt.style.use("default")


class EEGInterpretabilityEngine:
    """Analyze a single EEG window and visualize the model's attention."""

    def __init__(self, model, device, sampling_rate=256):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.sampling_rate = sampling_rate
        self.channel_names = [
            "FP1-F7",
            "F7-T7",
            "T7-P7",
            "P7-O1",
            "FP1-F3",
            "F3-C3",
            "C3-P3",
            "P3-O1",
            "FP2-F4",
            "F4-C4",
            "C4-P4",
            "P4-O2",
            "FP2-F8",
            "F8-T8",
            "T8-P8",
            "P8-O2",
            "FZ-CZ",
            "CZ-PZ",
            "P7-T7",
            "T7-FT9",
            "FT9-FT10",
            "FT10-T8",
            "T8-P8",
        ][:23]

    def analyze_single_window(self, eeg_window, eeg_metadata):
        """Run inference on one 2-second EEG window and capture attention weights."""
        eeg_tensor = torch.as_tensor(eeg_window, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output, feature_maps = self.model(eeg_tensor, return_attention=True)
            probabilities = F.softmax(output, dim=1).squeeze()
            prediction = torch.argmax(probabilities).item()

        attention_weights = feature_maps["attention_weights"].squeeze().numpy()
        downsampled_len = attention_weights.shape[0]

        return {
            "metadata": eeg_metadata,
            "prediction": "Seizure" if prediction == 1 else "Normal",
            "confidence": probabilities[prediction].item() * 100,
            "attention": attention_weights,
            "time_axis": np.linspace(0, 2.0, downsampled_len),
        }

    def create_visualization(self, analysis_report, save_path=None):
        """Create an attention plot and optionally save it to disk."""
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            gridspec_kw={"height_ratios": [1, 2]},
        )

        prediction = analysis_report["prediction"]
        confidence = analysis_report["confidence"]
        metadata = analysis_report["metadata"]

        fig.suptitle(
            (
                f"Interpretability Analysis for {metadata.get('file', 'N/A')} at "
                f"{metadata.get('start_sample', 0) / self.sampling_rate:.1f}s\n"
                f"Prediction: {prediction} (Confidence: {confidence:.1f}%) | "
                f"True Label: {'Seizure' if metadata.get('label') == 1 else 'Normal'}"
            ),
            fontsize=14,
            weight="bold",
        )

        ax1.plot(analysis_report["time_axis"], analysis_report["attention"], "r-", label="Model Attention")
        ax1.fill_between(
            analysis_report["time_axis"],
            analysis_report["attention"],
            color="red",
            alpha=0.3,
        )
        ax1.set_title("Temporal Attention")
        ax1.set_xlabel("Time within window (seconds)")
        ax1.set_ylabel("Attention Weight")
        ax1.grid(True, alpha=0.4)
        ax1.legend()

        eeg_window = metadata["window"]
        channel_activity = np.mean(np.abs(eeg_window), axis=1)
        most_active_channel_idx = int(np.argmax(channel_activity))
        time_axis_full = np.linspace(0, 2.0, eeg_window.shape[1])

        ax2.plot(
            time_axis_full,
            eeg_window[most_active_channel_idx, :],
            "b-",
            label=f"Raw EEG ({self.channel_names[most_active_channel_idx]})",
        )
        ax2.set_title("Raw EEG from Most Active Channel")
        ax2.set_xlabel("Time within window (seconds)")
        ax2.set_ylabel("EEG Amplitude (uV)", color="blue")
        ax2.grid(True, alpha=0.4)

        ax2_twin = ax2.twinx()
        attention_upsampled = np.interp(
            time_axis_full,
            analysis_report["time_axis"],
            analysis_report["attention"],
        )
        ax2_twin.fill_between(
            time_axis_full,
            attention_upsampled,
            color="red",
            alpha=0.3,
            label="Attention Overlay",
        )
        ax2_twin.set_ylabel("Attention Weight", color="red")

        fig.legend(loc="upper right", bbox_to_anchor=(0.92, 0.92))
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight")
            print(f"   Saved interpretability plot to {save_path}")

        plt.close()


class WholeFileAnalyzer:
    """Analyze an entire EDF file window-by-window to build a prediction timeline."""

    def __init__(self, model, processor, device):
        self.model = model.to(device)
        self.model.eval()
        self.processor = processor
        self.device = device

    def analyze_file(self, subject_id, file_name, save_dir="analysis_results"):
        """Process a full EDF file and generate a prediction timeline plot."""
        print(f"\nAnalyzing whole file: {file_name} for subject {subject_id}...")

        subject_dir = os.path.join(self.processor.data_dir, subject_id)
        file_path = os.path.join(subject_dir, file_name)
        eeg_data, _ = self.processor.load_edf_file(file_path)
        if eeg_data is None:
            return

        seizures_info = self.processor.load_subject_summary(subject_dir)
        seizures_in_file = [seizure for seizure in seizures_info if seizure["file"] == file_name]
        ictal_windows, interictal_windows = self.processor.create_windows(
            eeg_data,
            seizures_in_file,
            file_name,
            subject_id,
            for_training=False,
        )
        all_windows_data = sorted(
            ictal_windows + interictal_windows,
            key=lambda item: item[1]["start_sample"],
        )

        predictions = []
        confidences = []
        times = []
        true_labels = []

        with torch.no_grad():
            for window, metadata in all_windows_data:
                eeg_tensor = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(self.device)
                output = self.model(eeg_tensor)
                probabilities = F.softmax(output, dim=1).squeeze()
                pred_label = torch.argmax(probabilities).item()

                predictions.append(pred_label)
                confidences.append(probabilities[1].item())
                times.append(metadata["start_sample"] / self.processor.sampling_rate)
                true_labels.append(metadata["label"])

        self.create_timeline_visualization(
            times,
            predictions,
            confidences,
            true_labels,
            seizures_in_file,
            eeg_data.shape[1] / self.processor.sampling_rate,
            file_name,
            save_dir,
        )

    def create_timeline_visualization(
        self,
        times,
        preds,
        confs,
        true_labels,
        seizures,
        duration,
        file_name,
        save_dir,
    ):
        """Render a full-file prediction timeline and save it to disk."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
        fig.suptitle(f"Whole File Analysis: {file_name}", fontsize=16, weight="bold")

        ax1.plot(times, true_labels, "g-", label="Ground Truth", alpha=0.7)
        ax1.plot(times, preds, "r.", label="Model Prediction", markersize=4)
        ax1.set_title("Seizure Detection Timeline")
        ax1.set_ylabel("Label")
        ax1.set_ylim(-0.1, 1.1)
        ax1.set_xlim(0, duration)
        ax1.legend()
        ax1.grid(True, alpha=0.4)

        ax2.plot(times, confs, "b-", label="Seizure Confidence")
        ax2.fill_between(times, confs, color="blue", alpha=0.2)
        ax2.set_title('Model Confidence for "Seizure" Class')
        ax2.set_xlabel("Time (seconds)")
        ax2.set_ylabel("Confidence")
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_xlim(0, duration)
        ax2.legend()
        ax2.grid(True, alpha=0.4)

        for seizure in seizures:
            ax1.axvspan(seizure["start_time"], seizure["end_time"], color="orange", alpha=0.3, zorder=0)
            ax2.axvspan(seizure["start_time"], seizure["end_time"], color="orange", alpha=0.3, zorder=0)

        save_path = os.path.join(save_dir, f"{os.path.splitext(file_name)[0]}_timeline.png")
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        print(f"   Saved whole-file timeline to {save_path}")
        plt.close()
