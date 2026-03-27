# file: dataset.py

"""
Defines custom PyTorch Datasets for EEG data.

Includes:
1. EEGDataset: A simple map-style dataset that holds all data in memory.
2. SequenceIterableDataset: An advanced iterable-style dataset that streams
   data from disk, creating sequences on the fly for memory efficiency.
"""

import torch
from torch.utils.data import Dataset, IterableDataset
import numpy as np
import glob
from collections import defaultdict
import random
import os

class EEGDataset(Dataset):
    """
    Simple map-style PyTorch Dataset for EEG windowed data.

    This class holds a list of data samples in memory, making it suitable
    for smaller datasets or post-training analysis where all data can fit in RAM.
    """
    def __init__(self, data):
        """
        Initializes the dataset.

        Args:
            data (list): A list of tuples, where each tuple is
                         (window_array_or_sequence, metadata_dict).
        """
        self.data = data
    
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Retrieves a sample from the dataset at the given index.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            tuple: A tuple containing the data and its corresponding metadata.
        """
        window_or_sequence, metadata = self.data[idx]
        return window_or_sequence, metadata


class SequenceIterableDataset(IterableDataset):
    """
    An advanced iterable-style dataset that generates sequences of EEG windows on the fly.
    This is the most memory-efficient approach for large datasets.

    It performs all steps (chunking, windowing, sequencing) in a streaming fashion,
    never holding the entire dataset in memory. It also handles the balancing
    of ictal/interictal data during training.
    """
    def __init__(self, patient_list, processor, sequence_length=8, is_train=True):
        super(SequenceIterableDataset).__init__()
        self.patient_list = patient_list
        self.processor = processor
        self.sequence_length = sequence_length
        self.is_train = is_train

    def __iter__(self):
        """The core generator logic that the DataLoader will call."""
        # In training, we shuffle the order of patients each epoch for better randomness
        patient_list = list(self.patient_list)
        if self.is_train:
            random.shuffle(patient_list)

        # Create two independent generators, one for seizure sequences and one for normal sequences
        ictal_seq_gen = self._get_sequence_generator(patient_list, label=1)
        interictal_seq_gen = self._get_sequence_generator(patient_list, label=0)
        
        # In training, we enforce a balanced ratio by alternating between the generators
        if self.is_train:
            while True:
                try:
                    # Yield one seizure sequence
                    yield next(ictal_seq_gen)
                    # Then yield three normal sequences to approximate a 1:3 ratio
                    for _ in range(3):
                        yield next(interictal_seq_gen)
                except StopIteration:
                    # This epoch is done when one of the generators runs out of data
                    return
        else:
            # In validation/testing, we just want to see all the data, so we chain the generators
            yield from ictal_seq_gen
            yield from interictal_seq_gen

    def _get_sequence_generator(self, patient_list, label):
        """A helper generator that yields sequences of a specific class (ictal or interictal)."""
        for patient_id in patient_list:
            subject_dir = os.path.join(self.processor.data_dir, patient_id)
            seizures = self.processor.load_subject_summary(subject_dir)
            seizures_by_file = defaultdict(list)
            for s in seizures:
                seizures_by_file[s['file']].append(s)

            edf_files = sorted(glob.glob(os.path.join(subject_dir, "*.edf")))
            if self.is_train:
                random.shuffle(edf_files)
            
            for edf_path in edf_files:
                # Use the memory-efficient chunked reader to get windows from one file
                ictal_windows, interictal_windows = self.processor.get_windows_from_file_chunked(
                    edf_path, seizures_by_file[os.path.basename(edf_path)], patient_id
                )
                
                windows_to_process = ictal_windows if label == 1 else interictal_windows
                
                # Group the windows from this file into longer sequences
                if len(windows_to_process) >= self.sequence_length:
                    for i in range(len(windows_to_process) - self.sequence_length + 1):
                        sequence = windows_to_process[i : i + self.sequence_length]
                        
                        # The label and metadata for the entire sequence is taken from its final window
                        final_window_meta = sequence[-1][1]
                        sequence_of_arrays = [item[0] for item in sequence]
                        
                        # Yield the complete sequence and its metadata
                        yield (np.stack(sequence_of_arrays), final_window_meta)

# file: dataset.py

# ... (imports and EEGDataset class) ...

class WindowIterableDataset(IterableDataset):
    """
    A memory-efficient iterable dataset that yields SINGLE EEG windows on the fly.
    """
    def __init__(self, patient_list, processor, is_train=True):
        super(WindowIterableDataset).__init__()
        self.patient_list, self.processor, self.is_train = patient_list, processor, is_train

    def __iter__(self):
        patient_list = list(self.patient_list)
        if self.is_train:
            random.shuffle(patient_list)

        ictal_gen = self._get_window_generator(patient_list, label=1)
        interictal_gen = self._get_window_generator(patient_list, label=0)
        
        if self.is_train:
            # Training logic remains the same: 1:3 balanced stream
            while True:
                try:
                    yield next(ictal_gen)
                    for _ in range(15):  # Approximate real ratio 1:15
                        yield next(interictal_gen)
                except StopIteration:
                    return
        else:
            # --- THIS IS THE FIX ---
            # For validation/testing, interleave the generators to maintain
            # the true, imbalanced class distribution.
            ictal_exhausted = False
            interictal_exhausted = False
            
            # Count samples to approximate the true ratio
            num_ictal = sum(1 for _ in self._get_window_generator(patient_list, label=1))
            num_interictal = sum(1 for _ in self._get_window_generator(patient_list, label=0))
            
            if num_ictal == 0 or num_interictal == 0:
                # If one class is missing, just yield the other
                yield from ictal_gen
                yield from interictal_gen
                return

            ratio = num_interictal / num_ictal

            while not (ictal_exhausted and interictal_exhausted):
                # Yield one seizure window
                try:
                    yield next(ictal_gen)
                except StopIteration:
                    if not ictal_exhausted: ictal_exhausted = True
                
                # Yield `ratio` number of normal windows
                for _ in range(int(ratio)):
                    try:
                        yield next(interictal_gen)
                    except StopIteration:
                        if not interictal_exhausted: interictal_exhausted = True
                        break # Break inner loop
                
                # If both are exhausted, the outer loop will terminate
            # --- END OF FIX ---


    def _get_window_generator(self, patient_list, label):
        # ... (This helper function remains the same) ...
        for patient_id in patient_list:
            subject_dir = os.path.join(self.processor.data_dir, patient_id)
            seizures = self.processor.load_subject_summary(subject_dir)
            seizures_by_file = defaultdict(list)
            for s in seizures: seizures_by_file[s['file']].append(s)

            edf_files = sorted(glob.glob(os.path.join(subject_dir, "*.edf")))
            if self.is_train: random.shuffle(edf_files)
            
            for edf_path in edf_files:
                ictal_windows, interictal_windows = self.processor.get_windows_from_file_chunked(
                    edf_path, seizures_by_file[os.path.basename(edf_path)], patient_id
                )
                
                windows_to_yield = ictal_windows if label == 1 else interictal_windows
                if self.is_train: random.shuffle(windows_to_yield)
                # Use 'yield from' to yield all items from the list
                yield from windows_to_yield