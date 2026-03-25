# file: dataset.py

"""
Defines a custom PyTorch Dataset for EEG data.
"""
import torch
from torch.utils.data import Dataset

class EEGDataset(Dataset):
    """
    Custom PyTorch Dataset for EEG windowed data.

    This class wraps a list of EEG windows and their metadata, making it
    compatible with PyTorch's DataLoader.
    """
    def __init__(self, data):
        """
        Initializes the dataset.

        Args:
            data (list): A list of tuples, where each tuple is
                         (window_array, metadata_dict).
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
            tuple: A tuple containing:
                - torch.FloatTensor: The EEG window data.
                - torch.LongTensor: The label for the window (0 or 1).
                - dict: The metadata associated with the window.
        """
        window, metadata = self.data[idx]
        return torch.FloatTensor(window), torch.LongTensor([metadata['label']]).squeeze(), metadata