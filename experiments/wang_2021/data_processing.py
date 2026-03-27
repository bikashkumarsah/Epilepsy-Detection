# file: data_processing.py

"""
Handles all data loading and preprocessing tasks for the CHB-MIT dataset.
This version uses a memory-efficient, chunk-based reading approach with
correct logic for window and augmentation generation.
"""
import os
import glob
import re
import pyedflib
import numpy as np
from collections import defaultdict

class CHBMITDataProcessor:
    """
    Processes raw CHB-MIT EEG data into windowed segments for training and evaluation.
    """
    def __init__(self, data_dir, sampling_rate=256, window_size=2.0, 
                 overlap_ictal=0.8, overlap_interictal=0.0):
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.samples_per_window = int(window_size * sampling_rate)
        self.overlap_ictal = overlap_ictal
        self.overlap_interictal = overlap_interictal
        print("📋 CHB-MIT Data Processor Initialized.")

    def load_subject_summary(self, subject_dir):
        """
        Loads seizure information from the subject's summary text file.
        """
        summary_file = os.path.join(subject_dir, f"{os.path.basename(subject_dir)}-summary.txt")
        seizures = []
        if not os.path.exists(summary_file):
            return seizures
        
        with open(summary_file, 'r') as f:
            content = f.read()
        
        file_sections = re.split(r'File Name: ', content)[1:]
        for section in file_sections:
            lines = section.strip().split('\n')
            file_name = lines[0]
            num_seizures_match = re.search(r'Number of Seizures in File: (\d+)', section)
            num_seizures = int(num_seizures_match.group(1)) if num_seizures_match else 0
            
            if num_seizures > 0:
                starts = re.findall(r'Seizure(?: \d+)? Start Time: (\d+)', section)
                # Make regex robust to extra spaces after colon
                ends = re.findall(r'Seizure(?: \d+)? End Time:  ?(\d+)', section)
                for i in range(min(len(starts), len(ends))):
                    seizures.append({
                        'file': file_name,
                        'seizure_id': f"{file_name}_{i+1}",
                        'start_time': float(starts[i]),
                        'end_time': float(ends[i]),
                    })
        return seizures

    def get_windows_from_file_chunked(self, edf_path, seizures_in_file, subject_id):
        """
        Reads an EDF file in chunks and extracts ictal/interictal windows with correct logic.
        This is the core memory-efficient data extraction method.
        """
        try:
            f = pyedflib.EdfReader(edf_path)
        except Exception as e:
            print(f"   ❌ Error opening {os.path.basename(edf_path)}: {e}")
            return [], []

        file_name = os.path.basename(edf_path)
        n_channels_in_file = f.signals_in_file
        file_duration_samples = f.getNSamples()[0]
        
        target_channels = min(n_channels_in_file, 23)
        
        ictal_windows, interictal_windows = [], []
        
        seizure_intervals_samples = [
            (int(s['start_time'] * self.sampling_rate), int(s['end_time'] * self.sampling_rate), s['seizure_id'])
            for s in seizures_in_file
        ]
        
        # Define step sizes in samples
        step_ictal = int(self.samples_per_window * (1 - self.overlap_ictal))
        step_interictal = int(self.samples_per_window * (1 - self.overlap_interictal))
        if step_ictal == 0: step_ictal = 1 # Avoid infinite loop
        if step_interictal == 0: step_interictal = self.samples_per_window

        chunk_size_samples = self.sampling_rate * 300  # 5-minute chunks

        for chunk_start in range(0, file_duration_samples, chunk_size_samples):
            chunk_end = min(chunk_start + chunk_size_samples, file_duration_samples)
            
            try:
                chunk_data = np.zeros((target_channels, chunk_end - chunk_start), dtype=np.float32)
                for i in range(target_channels):
                    chunk_data[i, :] = f.readSignal(i, chunk_start, chunk_end - chunk_start).astype(np.float32)
            except Exception as e:
                print(f"   ❌ Error reading chunk from {file_name}: {e}")
                continue

            # Pad channels if necessary
            if chunk_data.shape[0] < 23:
                padding = np.zeros((23 - chunk_data.shape[0], chunk_data.shape[1]), dtype=np.float32)
                chunk_data = np.vstack([chunk_data, padding])

            # --- Simplified and Correct Windowing Logic ---
            # Process Ictal Windows
            for s_start, s_end, s_id in seizure_intervals_samples:
                for i in range(s_start, s_end - self.samples_per_window + 1, step_ictal):
                    # Check if this window falls within the current chunk
                    if chunk_start <= i < chunk_end:
                        window_start_in_chunk = i - chunk_start
                        window_end_in_chunk = window_start_in_chunk + self.samples_per_window
                        if window_end_in_chunk <= chunk_data.shape[1]:
                            window = chunk_data[:, window_start_in_chunk:window_end_in_chunk]
                            metadata = {'subject': subject_id, 'file': file_name, 'seizure_id': s_id, 'label': 1, 'start_sample': i}
                            ictal_windows.append((window, metadata))

            # Process Interictal Windows
            for i in range(chunk_start, chunk_end - self.samples_per_window + 1, step_interictal):
                is_interictal = True
                for s_start, s_end, _ in seizure_intervals_samples:
                    if not (i + self.samples_per_window <= s_start or i >= s_end):
                        is_interictal = False
                        break
                if is_interictal:
                    window_start_in_chunk = i - chunk_start
                    window_end_in_chunk = window_start_in_chunk + self.samples_per_window
                    if window_end_in_chunk <= chunk_data.shape[1]:
                        window = chunk_data[:, window_start_in_chunk:window_end_in_chunk]
                        metadata = {'subject': subject_id, 'file': file_name, 'seizure_id': None, 'label': 0, 'start_sample': i}
                        interictal_windows.append((window, metadata))

        f.close()
        return ictal_windows, interictal_windows

    def load_subject_data_chunked(self, patient_id):
        """
        Loads all data for a specific subject using the memory-efficient chunked reading method.
        """
        print(f"\n📂 Loading data for subject: {patient_id} (chunked)")
        subject_dir = os.path.join(self.data_dir, patient_id)
        seizures = self.load_subject_summary(subject_dir)
        seizures_by_file = defaultdict(list)
        for s in seizures:
            seizures_by_file[s['file']].append(s)

        edf_files = sorted(glob.glob(os.path.join(subject_dir, "*.edf")))
        
        all_ictal, all_interictal = [], []
        
        for edf_path in edf_files:
            file_name = os.path.basename(edf_path)
            ictal, interictal = self.get_windows_from_file_chunked(
                edf_path, seizures_by_file[file_name], patient_id
            )
            all_ictal.extend(ictal)
            all_interictal.extend(interictal)
        
        print(f"   ✅ Subject {patient_id} loaded. Found {len(all_ictal)} ictal and {len(all_interictal)} interictal windows.")
        return all_ictal, all_interictal