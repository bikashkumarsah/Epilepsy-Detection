# file: main.py

"""
Main execution script to run the patient-specific seizure detection experiment
based on Wang et al. (2021).

This script orchestrates the data processing, training, evaluation,
and advanced analysis.
"""
import torch
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report
import os
import argparse  # For CLI flags
import glob  # Import glob for the analysis section
import sys
from datetime import datetime

# Import our custom modules
from model import StackedCNN1D
from data_processing import CHBMITDataProcessor
from engine import train_and_evaluate_patient, calculate_event_metrics
from analysis import EEGInterpretabilityEngine, WholeFileAnalyzer

# ------------------------------------------------------------------
# Duplicate console output to a persistent log file (result.txt)
# ------------------------------------------------------------------
class _Tee:
    """Write console output to both terminal and a file."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

_log_fp = open('result.txt', 'a', encoding='utf-8')
_log_fp.write("\n\n===== Run started: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + " =====\n")
sys.stdout = _Tee(sys.stdout, _log_fp)
sys.stderr = _Tee(sys.stderr, _log_fp)

def main():
    """Main function to run the training and evaluation pipeline."""
    # ==================================================================
    # 1. CONFIGURATION
    # ==================================================================
    print("🧠 CORRECTED CHB-MIT EEG EPILEPSY DETECTION TRAINING")
    print("Faithful implementation of Wang et al. (2021) - Stacked 1D-CNN")
    print("="*70)

    DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
    MODELS_DIR = 'trained_models'
    ANALYSIS_DIR = 'analysis_results'
    
    # Use a list of subjects. To run the full paper, list all 24 subjects.
    # SUBJECT_LIST = ['chb01', 'chb02', ..., 'chb24']
    SUBJECT_LIST = ['chb01', 'chb02', 'chb03', 'chb04', 'chb05', 'chb06', 'chb07', 'chb08', 'chb09', 'chb10', 'chb11', 'chb12', 'chb13', 'chb14', 'chb15', 'chb16', 'chb17', 'chb18', 'chb19', 'chb20', 'chb21', 'chb22', 'chb23', 'chb24'] # A smaller list for faster testing
    
    EPOCHS = 30
    LEARNING_RATE = 0.001
    L_PARAM = 3  # Post-processing parameter for event detection

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    # Check for dataset
    if not os.path.exists(DATA_DIR):
        print(f"❌ CHB-MIT dataset not found at: {DATA_DIR}")
        print("Please download from PhysioNet and extract it to the project directory.")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")

    # ==================================================================
    # 2. DATA PROCESSING AND TRAINING LOOP
    # ==================================================================
    processor = CHBMITDataProcessor(data_dir=DATA_DIR, overlap_ictal=0.8)
    
    # ------------------------------------------------------------------
    # Compatibility wrapper for the updated data processing pipeline
    # The newer CHBMITDataProcessor provides `load_subject_data_chunked` which
    # returns only ictal and interictal windows. The existing training/analysis
    # pipeline, however, expects a `load_subject_data` method returning
    # (ictal, interictal, seizures). We monkey-patch a thin wrapper here to
    # bridge that gap without touching the rest of the codebase.
    # ------------------------------------------------------------------

    def _load_subject_data_wrapper(subject_id, for_training=True):
        """Wrapper to mimic the old `load_subject_data` signature."""
        # The new chunked loader already performs augmentation based on the
        # processor's overlap parameters, so the `for_training` flag is ignored.
        ictal, interictal = processor.load_subject_data_chunked(subject_id)
        # Retrieve seizure event metadata for the subject
        subject_dir = os.path.join(processor.data_dir, subject_id)
        seizures = processor.load_subject_summary(subject_dir)
        return ictal, interictal, seizures

    # Inject the wrapper so downstream code works unchanged
    processor.load_subject_data = _load_subject_data_wrapper

    # ------------------------------------------------------------------
    # Provide a compatible `load_edf_file` method expected by analysis.py
    # ------------------------------------------------------------------

    import pyedflib
    import numpy as np

    def _load_edf_file_wrapper(file_path):
        """Reads an EDF file and returns (signals, channel_labels)."""
        try:
            with pyedflib.EdfReader(file_path) as f:
                n_channels = f.signals_in_file
                signal_labels = f.getSignalLabels()
                signals = np.array([f.readSignal(i) for i in range(n_channels)], dtype=np.float32)
            # Standardize to 23 channels to match model input expectations
            n_channels, n_samples = signals.shape
            if n_channels > 23:
                signals = signals[:23, :]
            elif n_channels < 23:
                padding = np.zeros((23 - n_channels, n_samples), dtype=np.float32)
                signals = np.vstack([signals, padding])
            return signals, signal_labels
        except Exception as e:
            print(f"   ❌ Error loading {file_path}: {e}")
            return None, None

    processor.load_edf_file = _load_edf_file_wrapper

    # ------------------------------------------------------------------
    # Provide a compatible `create_windows` method expected by analysis.py
    # ------------------------------------------------------------------

    def _create_windows_wrapper(eeg_data, seizures_in_file, file_name, subject_id, for_training=True):
        """Mimic the original in-memory windowing logic for one EDF recording."""
        if eeg_data is None:
            return [], []

        n_channels, n_samples = eeg_data.shape
        if n_channels > 23:
            eeg_data = eeg_data[:23, :]
        elif n_channels < 23:
            padding = np.zeros((23 - n_channels, n_samples), dtype=np.float32)
            eeg_data = np.vstack([eeg_data, padding])

        ictal_windows, interictal_windows = [], []
        overlap = processor.overlap_ictal if for_training else 0.0
        step_ictal = int(processor.samples_per_window * (1 - overlap)) or 1
        step_interictal = int(processor.samples_per_window * (1 - processor.overlap_interictal)) or processor.samples_per_window

        seizure_intervals = [
            (int(s['start_time'] * processor.sampling_rate), int(s['end_time'] * processor.sampling_rate), s['seizure_id'])
            for s in seizures_in_file
        ]

        for start_s, end_s, seizure_id in seizure_intervals:
            for i in range(start_s, end_s - processor.samples_per_window + 1, step_ictal):
                window = eeg_data[:, i:i + processor.samples_per_window]
                metadata = {
                    'subject': subject_id,
                    'file': file_name,
                    'seizure_id': seizure_id,
                    'label': 1,
                    'start_sample': i,
                }
                ictal_windows.append((window, metadata))

        for i in range(0, n_samples - processor.samples_per_window + 1, step_interictal):
            is_interictal = True
            for start_s, end_s, _ in seizure_intervals:
                if not (i + processor.samples_per_window <= start_s or i >= end_s):
                    is_interictal = False
                    break
            if is_interictal:
                window = eeg_data[:, i:i + processor.samples_per_window]
                metadata = {
                    'subject': subject_id,
                    'file': file_name,
                    'seizure_id': None,
                    'label': 0,
                    'start_sample': i,
                }
                interictal_windows.append((window, metadata))

        return ictal_windows, interictal_windows

    processor.create_windows = _create_windows_wrapper

    all_patient_results = []
    
    for patient_id in SUBJECT_LIST:
        fold_results, _ = train_and_evaluate_patient(
            patient_id, processor, device, epochs=EPOCHS, lr=LEARNING_RATE,
            models_dir=MODELS_DIR  # Pass the directory to the engine to save models
        )
        if fold_results:
            # Flatten results from all folds for this patient
            patient_predictions = [item for fold in fold_results for item in fold]
            all_patient_results.extend(patient_predictions)

            # -----------------------------------------------------------
            # PER-PATIENT EVALUATION METRICS
            # -----------------------------------------------------------
            print("\n" + "-" * 70)
            print(f"📊 Evaluation for patient {patient_id}")
            print("-" * 70)

            # Segment-based metrics
            true_lbls = [p['true_label'] for p in patient_predictions]
            pred_lbls = [p['pred_label'] for p in patient_predictions]

            cm_pat = confusion_matrix(true_lbls, pred_lbls)
            if len(cm_pat.ravel()) == 4:
                tn, fp, fn, tp = cm_pat.ravel()
                sens = (tp / (tp + fn)) * 100 if (tp + fn) else 0
                spec = (tn / (tn + fp)) * 100 if (tn + fp) else 0
                acc = ((tp + tn) / (tp + tn + fp + fn)) * 100
                print("Segment-based Metrics:")
                print(f"   - Accuracy:    {acc:.2f}%")
                print(f"   - Sensitivity: {sens:.2f}% (Seizure segments)")
                print(f"   - Specificity: {spec:.2f}% (Normal segments)")

            # Event-based metrics
            preds_by_file = defaultdict(list)
            for pr in patient_predictions:
                preds_by_file[pr['file']].append(pr)

            sens_e, fdr_e, lat_e, det_e, tot_e = calculate_event_metrics(preds_by_file, L=L_PARAM)
            print("Event-based Metrics (L=3):")
            print(f"   - Sensitivity: {sens_e:.2f}% ({det_e}/{tot_e} seizures detected)")
            print(f"   - False Detection Rate (FDR): {fdr_e:.2f} / hour")
            print(f"   - Mean Latency: {lat_e:.2f} seconds")
            print("-" * 70 + "\n")

    if not all_patient_results:
        print("\n❌ No results generated. Check if subjects have enough seizures for K-fold CV.")
        return

    # ==================================================================
    # 3. AGGREGATE EVALUATION
    # ==================================================================
    print("\n" + "="*70)
    print("📊 FINAL EVALUATION ACROSS ALL TESTED FOLDS")
    print("="*70)

    # Segment-based Evaluation
    true_labels = [p['true_label'] for p in all_patient_results]
    pred_labels = [p['pred_label'] for p in all_patient_results]

    cm = confusion_matrix(true_labels, pred_labels)
    if len(cm.ravel()) == 4: # Ensure all classes are present
        tn, fp, fn, tp = cm.ravel()
        seg_sensitivity = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0
        seg_specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0
        seg_accuracy = ((tp + tn) / (tp + tn + fp + fn)) * 100

        print("Segment-based Metrics:")
        print(f"   - Accuracy:    {seg_accuracy:.2f}%")
        print(f"   - Sensitivity: {seg_sensitivity:.2f}% (Seizure segments)")
        print(f"   - Specificity: {seg_specificity:.2f}% (Normal segments)")
    
    print("\nClassification Report:")
    print(classification_report(true_labels, pred_labels, target_names=['Normal', 'Seizure'], zero_division=0))

    # Event-based Evaluation
    predictions_by_file = defaultdict(list)
    for p in all_patient_results:
        predictions_by_file[p['file']].append(p)
    event_sensitivity, fdr, mean_latency, detected, total = calculate_event_metrics(
        predictions_by_file, L=L_PARAM
    )

    print("\nEvent-based Metrics (L=3):")
    print(f"   - Sensitivity: {event_sensitivity:.2f}% ({detected}/{total} seizures detected)")
    print(f"   - False Detection Rate (FDR): {fdr:.2f} / hour")
    print(f"   - Mean Latency: {mean_latency:.2f} seconds")
    print("\n" + "="*70)

    # ==================================================================
    # 4. ADVANCED ANALYSIS
    # ==================================================================
    print("\n" + "="*70)
    print("🔬 RUNNING ADVANCED ANALYSIS")
    print("="*70)
    
    # We will run the analysis on the first subject from our list
    analysis_subject_id = SUBJECT_LIST[0]
    model_path = os.path.join(MODELS_DIR, f'{analysis_subject_id}_final_model.pth')

    if os.path.exists(model_path):
        print(f"Loading model from {model_path} for analysis...")
        model = StackedCNN1D(n_channels=23)
        model.load_state_dict(torch.load(model_path))
        
        # --- 4a. Individual Window Interpretability ---
        interpreter = EEGInterpretabilityEngine(model, device)
        print("\nAnalyzing a sample seizure window...")
        ictal, interictal, _ = processor.load_subject_data(analysis_subject_id, for_training=False)
        
        if ictal:
            window, meta = ictal[0]
            meta['window'] = window # Add window to metadata for visualization
            report = interpreter.analyze_single_window(window, meta)
            interpreter.create_visualization(report, save_path=os.path.join(ANALYSIS_DIR, 'seizure_window_analysis.png'))
        else:
            print(f"   No seizure windows found for subject {analysis_subject_id} to analyze.")
            
        if interictal:
            print("\nAnalyzing a sample normal window...")
            window, meta = interictal[0]
            meta['window'] = window
            report = interpreter.analyze_single_window(window, meta)
            interpreter.create_visualization(report, save_path=os.path.join(ANALYSIS_DIR, 'normal_window_analysis.png'))
        else:
            print(f"   No normal windows found for subject {analysis_subject_id} to analyze.")

        # --- 4b. Whole File Analysis ---
        analyzer = WholeFileAnalyzer(model, processor, device)
        
        # Find a file with seizures and one without for this subject
        subject_dir = os.path.join(DATA_DIR, analysis_subject_id)
        seizures_info = processor.load_subject_summary(subject_dir)
        seizure_files = {s['file'] for s in seizures_info}
        all_files = {os.path.basename(f) for f in glob.glob(os.path.join(subject_dir, '*.edf'))}
        normal_files = all_files - seizure_files

        if seizure_files:
            analyzer.analyze_file(analysis_subject_id, list(seizure_files)[0], save_dir=ANALYSIS_DIR)
        else:
            print(f"   No seizure files to analyze for {analysis_subject_id}.")

        if normal_files:
            analyzer.analyze_file(analysis_subject_id, list(normal_files)[0], save_dir=ANALYSIS_DIR)
        else:
            print(f"   No normal-only files to analyze for {analysis_subject_id}.")
    else:
        print(f"   Could not find saved model at {model_path}. Skipping analysis.")

if __name__ == "__main__":
    main()