# # file: data_processing.py

# """
# Handles all data loading and preprocessing tasks for the CHB-MIT dataset,
# following the methodology of Wang et al. (2021).
# """
# import os
# import glob
# import re
# import pyedflib
# import numpy as np
# from collections import defaultdict

# class CHBMITDataProcessor:
#     """
#     Processes raw CHB-MIT EEG data into windowed segments for training and evaluation.

#     This class is responsible for:
#     1. Parsing subject summary files to identify seizure events.
#     2. Loading multi-channel EEG data from EDF files.
#     3. Segmenting EEG data into 2-second windows.
#     4. Applying different overlap strategies for ictal and interictal data as per the paper.
#     """

#     def __init__(self, data_dir, sampling_rate=256, window_size=2.0, 
#                  overlap_ictal=0.8, overlap_interictal=0.0):
#         """
#         Initializes the data processor.

#         Args:
#             data_dir (str): Path to the root of the CHB-MIT dataset.
#             sampling_rate (int): The target sampling rate for the EEG data (256 Hz for CHB-MIT).
#             window_size (float): The duration of each EEG window in seconds.
#             overlap_ictal (float): The overlap ratio for ictal (seizure) windows.
#                                    Used for data augmentation during training.
#             overlap_interictal (float): The overlap ratio for interictal (normal) windows.
#         """
#         self.data_dir = data_dir
#         self.sampling_rate = sampling_rate
#         self.window_size = window_size
#         self.samples_per_window = int(window_size * sampling_rate)
#         self.overlap_ictal = overlap_ictal
#         self.overlap_interictal = overlap_interictal
#         print("📋 CHB-MIT Data Processor Initialized.")

#     def load_subject_summary(self, subject_dir):
#         """
#         Loads seizure information from the subject's summary text file.

#         Args:
#             subject_dir (str): The directory path for a specific subject.

#         Returns:
#             list: A list of dictionaries, where each dictionary represents a seizure
#                   event with its file, start time, and end time.
#         """
#         summary_file = os.path.join(subject_dir, f"{os.path.basename(subject_dir)}-summary.txt")
#         seizures = []
#         if not os.path.exists(summary_file):
#             return seizures
        
#         with open(summary_file, 'r') as f:
#             content = f.read()
        
#         # Use regex to robustly parse file sections
#         file_sections = re.split(r'File Name: ', content)[1:]
#         for section in file_sections:
#             lines = section.strip().split('\n')
#             file_name = lines[0]
#             num_seizures_match = re.search(r'Number of Seizures in File: (\d+)', section)
#             num_seizures = int(num_seizures_match.group(1)) if num_seizures_match else 0
            
#             if num_seizures > 0:
#                 starts = re.findall(r'Seizure(?: \d+)? Start Time: (\d+)', section)
#                 ends = re.findall(r'Seizure(?: \d+)? End Time: ?(\d+)', section)
#                 for i in range(min(len(starts), len(ends))):
#                     seizures.append({
#                         'file': file_name,
#                         'seizure_id': f"{file_name}_{i+1}",
#                         'start_time': float(starts[i]),
#                         'end_time': float(ends[i]),
#                     })
#         return seizures

#     def load_edf_file(self, file_path):
#         """
#         Loads EEG data and signal labels from a single EDF file.

#         Args:
#             file_path (str): The full path to the .edf file.

#         Returns:
#             tuple: A tuple containing:
#                 - np.ndarray: The EEG data as a (channels x samples) numpy array.
#                 - list: A list of signal labels (channel names).
#             Returns (None, None) if the file cannot be loaded.
#         """
#         try:
#             with pyedflib.EdfReader(file_path) as f:
#                 n_channels = f.signals_in_file
#                 signal_labels = f.getSignalLabels()
#                 signals = np.array([f.readSignal(i) for i in range(n_channels)])
#             return signals, signal_labels
#         except Exception as e:
#             print(f"   ❌ Error loading {file_path}: {e}")
#             return None, None

#     def create_windows(self, eeg_data, seizures_in_file, file_name, subject_id, for_training):
#         """
#         Creates 2-second windows from a full EEG recording file.

#         Args:
#             eeg_data (np.ndarray): The raw EEG data for one file.
#             seizures_in_file (list): A list of seizure events in this file.
#             file_name (str): The name of the EEG file being processed.
#             subject_id (str): The identifier for the subject.
#             for_training (bool): If True, applies overlap augmentation to ictal data.

#         Returns:
#             tuple: A tuple containing (ictal_windows, interictal_windows).
#                    Each is a list of (window_array, metadata_dict) tuples.
#         """
#         if eeg_data is None:
#             return [], []

#         # Standardize to 23 channels as per the paper's focus
#         n_channels, n_samples = eeg_data.shape
#         if n_channels > 23:
#             eeg_data = eeg_data[:23, :]
#         elif n_channels < 23:
#             padding = np.zeros((23 - n_channels, n_samples))
#             eeg_data = np.vstack([eeg_data, padding])

#         ictal_windows, interictal_windows = [], []
        
#         # Create ictal windows with overlap for augmentation (if training)
#         overlap = self.overlap_ictal if for_training else 0.0
#         step_ictal = int(self.samples_per_window * (1 - overlap))

#         for seizure in seizures_in_file:
#             start_s = int(seizure['start_time'] * self.sampling_rate)
#             end_s = int(seizure['end_time'] * self.sampling_rate)
            
#             for i in range(start_s, end_s - self.samples_per_window + 1, step_ictal):
#                 window = eeg_data[:, i:i + self.samples_per_window]
#                 metadata = {'subject': subject_id, 'file': file_name, 'seizure_id': seizure['seizure_id'], 'label': 1, 'start_sample': i}
#                 ictal_windows.append((window, metadata))

#         # Create interictal windows with specified overlap (usually none)
#         step_interictal = int(self.samples_per_window * (1 - self.overlap_interictal))
#         seizure_intervals = [(int(s['start_time'] * self.sampling_rate), int(s['end_time'] * self.sampling_rate)) for s in seizures_in_file]
        
#         for i in range(0, n_samples - self.samples_per_window + 1, step_interictal):
#             is_interictal = True
#             for start_s, end_s in seizure_intervals:
#                 if not (i + self.samples_per_window <= start_s or i >= end_s):
#                     is_interictal = False
#                     break
#             if is_interictal:
#                 window = eeg_data[:, i:i + self.samples_per_window]
#                 metadata = {'subject': subject_id, 'file': file_name, 'seizure_id': None, 'label': 0, 'start_sample': i}
#                 interictal_windows.append((window, metadata))

#         return ictal_windows, interictal_windows

#     def load_subject_data(self, subject_id, for_training=True):
#         """
#         Loads all data for a specific subject, creating ictal and interictal windows.

#         Args:
#             subject_id (str): The subject identifier (e.g., 'chb01').
#             for_training (bool): Flag passed to create_windows to control augmentation.

#         Returns:
#             tuple: A tuple containing:
#                 - list: All ictal windows for the subject.
#                 - list: All interictal windows for the subject.
#                 - list: All seizure event information for the subject.
#         """
#         subject_dir = os.path.join(self.data_dir, subject_id)
#         if not os.path.exists(subject_dir):
#             print(f"   ❌ Subject directory not found: {subject_dir}")
#             return [], [], []

#         print(f"\n📂 Loading data for subject: {subject_id}")
#         seizures = self.load_subject_summary(subject_dir)
#         seizures_by_file = defaultdict(list)
#         for s in seizures:
#             seizures_by_file[s['file']].append(s)

#         edf_files = sorted(glob.glob(os.path.join(subject_dir, "*.edf")))
        
#         all_ictal, all_interictal = [], []
        
#         for edf_file in edf_files:
#             file_name = os.path.basename(edf_file)
#             eeg_data, _ = self.load_edf_file(edf_file)
#             if eeg_data is not None:
#                 ictal, interictal = self.create_windows(eeg_data, seizures_by_file[file_name], file_name, subject_id, for_training)
#                 all_ictal.extend(ictal)
#                 all_interictal.extend(interictal)
        
#         print(f"   ✅ Loaded {len(all_ictal)} ictal and {len(all_interictal)} interictal windows.")
#         return all_ictal, all_interictal, seizures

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