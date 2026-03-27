#!/usr/bin/env python
"""
run_advanced_analysis.py
-----------------------
Utility script to execute ONLY the advanced interpretability and whole-file
analysis pipeline once models have already been trained.

Usage example:
    python run_advanced_analysis.py --subject chb01

If no subject is specified, the script defaults to the first entry of
SUBJECT_LIST. Adjust DATA_DIR and MODELS_DIR below if your folder structure
is different.
"""
import os
import glob
import argparse
from collections import defaultdict

import torch
import numpy as np
import pyedflib

from model import StackedCNN1D
from data_processing import CHBMITDataProcessor
from analysis import EEGInterpretabilityEngine, WholeFileAnalyzer

# -----------------------------------------------------------------------------
# Configuration (edit if necessary)
# -----------------------------------------------------------------------------
DATA_DIR = 'chb-mit-scalp-eeg-database-1.0.0'
MODELS_DIR = 'trained_models'
ANALYSIS_DIR = 'analysis_results'

# Full list of CHB-MIT subjects (modify to limit subjects analysed)
SUBJECT_LIST = [
    'chb01', 'chb02', 'chb03', 'chb04', 'chb05', 'chb06', 'chb07', 'chb08',
    'chb09', 'chb10', 'chb11', 'chb12', 'chb13', 'chb14', 'chb15', 'chb16',
    'chb17', 'chb18', 'chb19', 'chb20', 'chb21', 'chb22', 'chb23', 'chb24'
]

# -----------------------------------------------------------------------------
# Duplicate all console output to a log file for easier review
# -----------------------------------------------------------------------------
import sys
from datetime import datetime

def _setup_logging(log_path: str):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                try:
                    s.write(data)
                    s.flush()
                except UnicodeEncodeError:
                    # Handle encoding errors by replacing problematic characters
                    safe_data = data.encode('ascii', 'replace').decode('ascii')
                    s.write(safe_data)
                    s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()
    fp = open(log_path, 'a', encoding='utf-8')
    fp.write("\n\n===== Analysis run: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + " =====\n")
    sys.stdout = _Tee(sys.stdout, fp)
    sys.stderr = _Tee(sys.stderr, fp)

# Initialise logging immediately
_setup_logging(os.path.join('analysis_results', 'analysis_log.txt'))

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def build_compatible_processor(data_dir: str) -> CHBMITDataProcessor:
    """Returns a CHBMITDataProcessor instance patched for legacy compatibility."""
    processor = CHBMITDataProcessor(data_dir=data_dir, overlap_ictal=0.8)

    # --- Wrapper for legacy `load_subject_data` expectation ------------------
    def _load_subject_data_wrapper(subject_id, for_training=True):
        ictal, interictal = processor.load_subject_data_chunked(subject_id)
        subject_dir = os.path.join(processor.data_dir, subject_id)
        seizures = processor.load_subject_summary(subject_dir)
        return ictal, interictal, seizures

    processor.load_subject_data = _load_subject_data_wrapper  # type: ignore

    # --- Wrapper for legacy `load_edf_file` expectation ----------------------
    def _load_edf_file_wrapper(file_path):
        try:
            with pyedflib.EdfReader(file_path) as f:
                n_ch = f.signals_in_file
                labels = f.getSignalLabels()
                signals = np.array([f.readSignal(i) for i in range(n_ch)], dtype=np.float32)
            # Standardise channel count to 23
            n_ch, n_samp = signals.shape
            if n_ch > 23:
                signals = signals[:23, :]
            elif n_ch < 23:
                signals = np.vstack([signals, np.zeros((23 - n_ch, n_samp), dtype=np.float32)])
            return signals, labels
        except Exception as e:
            print(f"   ❌ Error loading {file_path}: {e}")
            return None, None

    processor.load_edf_file = _load_edf_file_wrapper  # type: ignore

    # --- Wrapper for legacy `create_windows` expectation --------------------
    def _create_windows_wrapper(eeg_data, seizures_in_file, file_name, subject_id, for_training=True):
        """Mimic original windowing logic for a single recording."""
        if eeg_data is None:
            return [], []

        n_channels, n_samples = eeg_data.shape
        # Ensure 23 channels
        if n_channels > 23:
            eeg_data = eeg_data[:23, :]
        elif n_channels < 23:
            pad = np.zeros((23 - n_channels, n_samples), dtype=eeg_data.dtype)
            eeg_data = np.vstack([eeg_data, pad])

        ictal_windows, interictal_windows = [], []

        # Ictal window parameters
        overlap = processor.overlap_ictal if for_training else 0.0
        step_ictal = int(processor.samples_per_window * (1 - overlap)) or 1

        # Interictal step (usually no overlap)
        step_interictal = int(processor.samples_per_window * (1 - processor.overlap_interictal)) or processor.samples_per_window

        seizure_intervals = [
            (int(s['start_time'] * processor.sampling_rate), int(s['end_time'] * processor.sampling_rate), s['seizure_id'])
            for s in seizures_in_file
        ]

        # Generate ictal windows with overlap
        for start_s, end_s, seiz_id in seizure_intervals:
            for i in range(start_s, end_s - processor.samples_per_window + 1, step_ictal):
                window = eeg_data[:, i:i + processor.samples_per_window]
                meta = {
                    'subject': subject_id,
                    'file': file_name,
                    'seizure_id': seiz_id,
                    'label': 1,
                    'start_sample': i,
                }
                ictal_windows.append((window, meta))

        # Generate interictal windows
        for i in range(0, n_samples - processor.samples_per_window + 1, step_interictal):
            # Check if window overlaps with any seizure interval
            is_interictal = True
            for s_start, s_end, _ in seizure_intervals:
                if not (i + processor.samples_per_window <= s_start or i >= s_end):
                    is_interictal = False
                    break
            if is_interictal:
                window = eeg_data[:, i:i + processor.samples_per_window]
                meta = {
                    'subject': subject_id,
                    'file': file_name,
                    'seizure_id': None,
                    'label': 0,
                    'start_sample': i,
                }
                interictal_windows.append((window, meta))

        return ictal_windows, interictal_windows

    processor.create_windows = _create_windows_wrapper  # type: ignore
    return processor

# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run advanced EEG analysis using pre-trained models.")
    parser.add_argument('--subject', type=str, default=None,
                        help='Subject ID to analyse (e.g., chb01). Defaults to first in list.')
    parser.add_argument('--file', type=str, default=None,
                        help='Specific EDF file to analyze (e.g., chb01_14.edf). If not specified, analyzes sample files.')
    args = parser.parse_args()

    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"CHB-MIT dataset not found at '{DATA_DIR}'. Please update DATA_DIR.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Build data processor with compatibility shims
    processor = build_compatible_processor(DATA_DIR)

    # Determine which subject to analyse
    subject_id = args.subject if args.subject else SUBJECT_LIST[0]
    best_model_path = os.path.join(MODELS_DIR, f"{subject_id}_best_model.pth")
    final_model_path = os.path.join(MODELS_DIR, f"{subject_id}_final_model.pth")
    model_path = best_model_path if os.path.exists(best_model_path) else final_model_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Pre-trained model for {subject_id} not found at '{best_model_path}' or '{final_model_path}'. "
            "Ensure you have trained the model or specify the correct MODELS_DIR.")

    print(f"Running advanced analysis for subject {subject_id}\n")
    if args.file:
        print(f"Analyzing specific file: {args.file}\n")
    
    print(f"Loading model from {model_path} ...")
    model = StackedCNN1D(n_channels=23)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # ---------------------------------------------------------------------
    # File-specific analysis if requested
    # ---------------------------------------------------------------------
    if args.file and args.file != 'all':
        # Analyze specific file
        subject_dir = os.path.join(DATA_DIR, subject_id)
        file_path = os.path.join(subject_dir, args.file)
        
        if not os.path.exists(file_path):
            print(f"Error: File {args.file} not found for subject {subject_id}")
            return
        
        print(f"\nAnalyzing file: {args.file}")
        
        # Load seizure information for this subject
        seizures_info = processor.load_subject_summary(subject_dir)
        file_seizures = [s for s in seizures_info if s['file'] == args.file]
        
        # Load and process the specific file
        eeg_data, labels = processor.load_edf_file(file_path)
        if eeg_data is not None:
            # Create windows for this specific file
            ictal_windows, interictal_windows = processor.create_windows(
                eeg_data, file_seizures, args.file, subject_id, for_training=False
            )
            
            # Individual Window Interpretability
            interpreter = EEGInterpretabilityEngine(model, device)
            
            if ictal_windows:
                print(f"   Analyzing seizure window from {args.file} ...")
                win, meta = ictal_windows[0]
                meta['window'] = win
                report = interpreter.analyze_single_window(win, meta)
                output_file = os.path.join(ANALYSIS_DIR, f"{subject_id}_{args.file.replace('.edf', '')}_seizure_analysis.png")
                interpreter.create_visualization(report, output_file)
                print(f"   Saved: {os.path.basename(output_file)}")
            
            if interictal_windows:
                print(f"   Analyzing normal window from {args.file} ...")
                win, meta = interictal_windows[0]
                meta['window'] = win
                report = interpreter.analyze_single_window(win, meta)
                output_file = os.path.join(ANALYSIS_DIR, f"{subject_id}_{args.file.replace('.edf', '')}_normal_analysis.png")
                interpreter.create_visualization(report, output_file)
                print(f"   Saved: {os.path.basename(output_file)}")
            
            # Whole-file Timeline Analysis
            analyzer = WholeFileAnalyzer(model, processor, device)
            print(f"   Generating timeline for {args.file} ...")
            analyzer.analyze_file(subject_id, args.file, save_dir=ANALYSIS_DIR)
            timeline_file = f"{subject_id}_{args.file.replace('.edf', '')}_timeline.png"
            print(f"   Saved: {timeline_file}")
            
        else:
            print(f"   Error: Could not load EEG data from {args.file}")
        
        print(f"\nAnalysis complete for {args.file}")
        return

    # ---------------------------------------------------------------------
    # 4a. Individual Window Interpretability (original behavior)
    # ---------------------------------------------------------------------
    interpreter = EEGInterpretabilityEngine(model, device)
    ictal, interictal, _ = processor.load_subject_data(subject_id, for_training=False)

    if ictal:
        print("\nAnalyzing a sample seizure window ...")
        win, meta = ictal[0]
        meta['window'] = win
        report = interpreter.analyze_single_window(win, meta)
        interpreter.create_visualization(report, os.path.join(ANALYSIS_DIR, 'seizure_window_analysis.png'))
    else:
        print(f"   No seizure windows found for {subject_id} to analyze.")

    if interictal:
        print("\nAnalyzing a sample normal window ...")
        win, meta = interictal[0]
        meta['window'] = win
        report = interpreter.analyze_single_window(win, meta)
        interpreter.create_visualization(report, os.path.join(ANALYSIS_DIR, 'normal_window_analysis.png'))
    else:
        print(f"   No normal windows found for {subject_id} to analyze.")

    # ---------------------------------------------------------------------
    # 4b. Whole-file Timeline Analysis (original behavior)
    # ---------------------------------------------------------------------
    analyzer = WholeFileAnalyzer(model, processor, device)

    subject_dir = os.path.join(DATA_DIR, subject_id)
    seizures_info = processor.load_subject_summary(subject_dir)
    seizure_files = {s['file'] for s in seizures_info}
    all_files = {os.path.basename(f) for f in glob.glob(os.path.join(subject_dir, '*.edf'))}
    normal_files = all_files - seizure_files

    if seizure_files:
        analyzer.analyze_file(subject_id, list(seizure_files)[0], save_dir=ANALYSIS_DIR)
    else:
        print(f"   No seizure files found for {subject_id}.")

    if normal_files:
        analyzer.analyze_file(subject_id, list(normal_files)[0], save_dir=ANALYSIS_DIR)
    else:
        print(f"   No normal-only files found for {subject_id}.")

if __name__ == '__main__':
    main() 