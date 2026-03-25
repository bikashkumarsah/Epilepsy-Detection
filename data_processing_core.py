"""
Core data loading and preprocessing utilities for the CHB-MIT scalp EEG dataset.
"""

import glob
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyedflib

WindowSample = Tuple[np.ndarray, Dict[str, Any]]
SeizureInterval = Tuple[int, int, str]


class CHBMITDataProcessor:
    """Load EDF files and convert them into labeled EEG windows."""

    target_channels = 23
    chunk_duration_seconds = 300

    def __init__(
        self,
        data_dir: str,
        sampling_rate: int = 256,
        window_size: float = 2.0,
        overlap_ictal: float = 0.8,
        overlap_interictal: float = 0.0,
    ) -> None:
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.samples_per_window = int(round(window_size * sampling_rate))
        self.overlap_ictal = overlap_ictal
        self.overlap_interictal = overlap_interictal

        if self.samples_per_window <= 0:
            raise ValueError("window_size and sampling_rate must produce at least one sample per window.")
        if not 0.0 <= overlap_ictal < 1.0:
            raise ValueError("overlap_ictal must be in the range [0.0, 1.0).")
        if not 0.0 <= overlap_interictal < 1.0:
            raise ValueError("overlap_interictal must be in the range [0.0, 1.0).")

        print("CHB-MIT data processor initialized.")

    def _resolve_step_size(self, overlap: float) -> int:
        return max(1, int(self.samples_per_window * (1.0 - overlap)))

    def _select_channel_indices(self, signal_labels: Sequence[str]) -> List[int]:
        """Prefer EEG channels and ignore dummy, ECG, and VNS signals."""
        selected_indices = []

        for index, label in enumerate(signal_labels):
            normalized = label.strip().upper()
            if not normalized or normalized == "-":
                continue
            if "ECG" in normalized or "VNS" in normalized:
                continue
            selected_indices.append(index)

        return selected_indices[: self.target_channels]

    def _pad_or_trim_channels(self, eeg_data: np.ndarray) -> np.ndarray:
        eeg_data = np.asarray(eeg_data, dtype=np.float32)

        if eeg_data.shape[0] >= self.target_channels:
            return eeg_data[: self.target_channels]

        padding = np.zeros(
            (self.target_channels - eeg_data.shape[0], eeg_data.shape[1]),
            dtype=np.float32,
        )
        return np.vstack([eeg_data, padding])

    def _build_metadata(
        self,
        subject_id: str,
        file_name: str,
        seizure_id: Optional[str],
        label: int,
        start_sample: int,
    ) -> Dict[str, Any]:
        return {
            "subject": subject_id,
            "file": file_name,
            "seizure_id": seizure_id,
            "label": label,
            "start_sample": start_sample,
        }

    def _get_seizure_intervals(self, seizures_in_file: Sequence[Dict[str, Any]]) -> List[SeizureInterval]:
        return [
            (
                int(seizure["start_time"] * self.sampling_rate),
                int(seizure["end_time"] * self.sampling_rate),
                seizure["seizure_id"],
            )
            for seizure in seizures_in_file
        ]

    def _window_overlaps_seizure(
        self,
        window_start: int,
        seizure_intervals: Sequence[SeizureInterval],
    ) -> bool:
        window_end = window_start + self.samples_per_window
        return any(
            not (window_end <= seizure_start or window_start >= seizure_end)
            for seizure_start, seizure_end, _ in seizure_intervals
        )

    def load_subject_summary(self, subject_dir: str) -> List[Dict[str, Any]]:
        """Parse seizure timings from a CHB-MIT subject summary file."""
        summary_file = os.path.join(subject_dir, f"{os.path.basename(subject_dir)}-summary.txt")
        seizures: List[Dict[str, Any]] = []

        if not os.path.exists(summary_file):
            return seizures

        with open(summary_file, "r", encoding="utf-8", errors="ignore") as file_obj:
            content = file_obj.read()

        file_sections = re.split(r"File Name:\s*", content)[1:]
        for section in file_sections:
            lines = section.strip().splitlines()
            if not lines:
                continue

            file_name = lines[0].strip()
            num_seizures_match = re.search(r"Number of Seizures in File:\s*(\d+)", section)
            num_seizures = int(num_seizures_match.group(1)) if num_seizures_match else 0

            if num_seizures == 0:
                continue

            starts = re.findall(r"Seizure(?: \d+)? Start Time:\s*(\d+)", section)
            ends = re.findall(r"Seizure(?: \d+)? End Time:\s*(\d+)", section)

            for index, (start_time, end_time) in enumerate(zip(starts, ends), start=1):
                seizures.append(
                    {
                        "file": file_name,
                        "seizure_id": f"{file_name}_{index}",
                        "start_time": float(start_time),
                        "end_time": float(end_time),
                    }
                )

        return seizures

    def load_edf_file(self, file_path: str) -> Tuple[Optional[np.ndarray], List[str]]:
        """Load a full EDF file into memory for analysis workflows."""
        try:
            reader = pyedflib.EdfReader(file_path)
        except Exception as exc:
            print(f"   Failed to open {os.path.basename(file_path)}: {exc}")
            return None, []

        try:
            signal_labels = reader.getSignalLabels()
            selected_indices = self._select_channel_indices(signal_labels)
            if not selected_indices:
                print(f"   No usable EEG channels found in {os.path.basename(file_path)}.")
                return None, []

            signals = np.vstack(
                [reader.readSignal(index).astype(np.float32) for index in selected_indices]
            )
            selected_labels = [signal_labels[index] for index in selected_indices]
            return self._pad_or_trim_channels(signals), selected_labels
        except Exception as exc:
            print(f"   Failed to load {os.path.basename(file_path)}: {exc}")
            return None, []
        finally:
            reader.close()

    def create_windows(
        self,
        eeg_data: np.ndarray,
        seizures_in_file: Sequence[Dict[str, Any]],
        file_name: str,
        subject_id: str,
        for_training: bool,
    ) -> Tuple[List[WindowSample], List[WindowSample]]:
        """Create ictal and interictal windows from an in-memory EEG array."""
        if eeg_data is None:
            return [], []

        eeg_data = self._pad_or_trim_channels(eeg_data)
        seizure_intervals = self._get_seizure_intervals(seizures_in_file)
        ictal_windows: List[WindowSample] = []
        interictal_windows: List[WindowSample] = []

        step_ictal = self._resolve_step_size(self.overlap_ictal if for_training else 0.0)
        step_interictal = self._resolve_step_size(self.overlap_interictal)
        max_window_start = eeg_data.shape[1] - self.samples_per_window + 1
        if max_window_start <= 0:
            return ictal_windows, interictal_windows

        for seizure_start, seizure_end, seizure_id in seizure_intervals:
            seizure_window_stop = seizure_end - self.samples_per_window + 1
            if seizure_window_stop <= seizure_start:
                continue

            for window_start in range(seizure_start, seizure_window_stop, step_ictal):
                window_end = window_start + self.samples_per_window
                window = eeg_data[:, window_start:window_end].copy()
                metadata = self._build_metadata(subject_id, file_name, seizure_id, 1, window_start)
                ictal_windows.append((window, metadata))

        for window_start in range(0, max_window_start, step_interictal):
            if self._window_overlaps_seizure(window_start, seizure_intervals):
                continue

            window_end = window_start + self.samples_per_window
            window = eeg_data[:, window_start:window_end].copy()
            metadata = self._build_metadata(subject_id, file_name, None, 0, window_start)
            interictal_windows.append((window, metadata))

        return ictal_windows, interictal_windows

    def get_windows_from_file_chunked(
        self,
        edf_path: str,
        seizures_in_file: Sequence[Dict[str, Any]],
        subject_id: str,
        for_training: bool = True,
    ) -> Tuple[List[WindowSample], List[WindowSample]]:
        """
        Extract windows from an EDF file using chunked reads.

        Each chunk includes a short look-ahead buffer so valid windows that cross
        chunk boundaries are still captured.
        """
        try:
            reader = pyedflib.EdfReader(edf_path)
        except Exception as exc:
            print(f"   Failed to open {os.path.basename(edf_path)}: {exc}")
            return [], []

        try:
            signal_labels = reader.getSignalLabels()
            selected_indices = self._select_channel_indices(signal_labels)
            if not selected_indices:
                print(f"   No usable EEG channels found in {os.path.basename(edf_path)}.")
                return [], []

            file_name = os.path.basename(edf_path)
            file_duration_samples = int(reader.getNSamples()[selected_indices[0]])
            chunk_size_samples = self.sampling_rate * self.chunk_duration_seconds
            seizure_intervals = self._get_seizure_intervals(seizures_in_file)
            step_ictal = self._resolve_step_size(self.overlap_ictal if for_training else 0.0)
            step_interictal = self._resolve_step_size(self.overlap_interictal)

            ictal_windows: List[WindowSample] = []
            interictal_windows: List[WindowSample] = []
            max_window_start = file_duration_samples - self.samples_per_window + 1

            if max_window_start <= 0:
                return ictal_windows, interictal_windows

            for chunk_start in range(0, file_duration_samples, chunk_size_samples):
                base_chunk_end = min(chunk_start + chunk_size_samples, file_duration_samples)
                read_end = min(base_chunk_end + self.samples_per_window - 1, file_duration_samples)
                read_length = read_end - chunk_start
                if read_length <= 0:
                    continue

                try:
                    chunk_data = np.vstack(
                        [
                            reader.readSignal(index, chunk_start, read_length).astype(np.float32)
                            for index in selected_indices
                        ]
                    )
                except Exception as exc:
                    print(f"   Failed to read chunk from {file_name}: {exc}")
                    continue

                chunk_data = self._pad_or_trim_channels(chunk_data)
                chunk_window_stop = min(base_chunk_end, max_window_start)

                for seizure_start, seizure_end, seizure_id in seizure_intervals:
                    seizure_window_stop = seizure_end - self.samples_per_window + 1
                    if seizure_window_stop <= seizure_start:
                        continue

                    for window_start in range(seizure_start, seizure_window_stop, step_ictal):
                        if not chunk_start <= window_start < base_chunk_end:
                            continue

                        window_offset = window_start - chunk_start
                        window_end = window_offset + self.samples_per_window
                        if window_end > chunk_data.shape[1]:
                            continue

                        window = chunk_data[:, window_offset:window_end].copy()
                        metadata = self._build_metadata(subject_id, file_name, seizure_id, 1, window_start)
                        ictal_windows.append((window, metadata))

                for window_start in range(chunk_start, chunk_window_stop, step_interictal):
                    if self._window_overlaps_seizure(window_start, seizure_intervals):
                        continue

                    window_offset = window_start - chunk_start
                    window_end = window_offset + self.samples_per_window
                    if window_end > chunk_data.shape[1]:
                        continue

                    window = chunk_data[:, window_offset:window_end].copy()
                    metadata = self._build_metadata(subject_id, file_name, None, 0, window_start)
                    interictal_windows.append((window, metadata))

            return ictal_windows, interictal_windows
        finally:
            reader.close()

    def load_subject_data(
        self,
        subject_id: str,
        for_training: bool = True,
        use_chunked: Optional[bool] = None,
    ) -> Tuple[List[WindowSample], List[WindowSample], List[Dict[str, Any]]]:
        """Load all windows for a subject using either chunked or full-file reads."""
        if use_chunked is None:
            use_chunked = for_training

        subject_dir = os.path.join(self.data_dir, subject_id)
        if not os.path.isdir(subject_dir):
            print(f"   Subject directory not found: {subject_dir}")
            return [], [], []

        mode = "chunked" if use_chunked else "in-memory"
        print(f"\nLoading subject {subject_id} using {mode} reads...")

        seizures = self.load_subject_summary(subject_dir)
        seizures_by_file: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for seizure in seizures:
            seizures_by_file[seizure["file"]].append(seizure)

        edf_files = sorted(glob.glob(os.path.join(subject_dir, "*.edf")))
        if not edf_files:
            print(f"   No EDF files found for {subject_id}.")
            return [], [], seizures

        all_ictal: List[WindowSample] = []
        all_interictal: List[WindowSample] = []

        for edf_path in edf_files:
            file_name = os.path.basename(edf_path)

            if use_chunked:
                ictal_windows, interictal_windows = self.get_windows_from_file_chunked(
                    edf_path,
                    seizures_by_file[file_name],
                    subject_id,
                    for_training=for_training,
                )
            else:
                eeg_data, _ = self.load_edf_file(edf_path)
                ictal_windows, interictal_windows = self.create_windows(
                    eeg_data,
                    seizures_by_file[file_name],
                    file_name,
                    subject_id,
                    for_training=for_training,
                )

            all_ictal.extend(ictal_windows)
            all_interictal.extend(interictal_windows)

        print(f"   Loaded {len(all_ictal)} ictal and {len(all_interictal)} interictal windows.")
        return all_ictal, all_interictal, seizures

    def load_subject_data_chunked(
        self,
        subject_id: str,
        for_training: bool = True,
    ) -> Tuple[List[WindowSample], List[WindowSample], List[Dict[str, Any]]]:
        """Backward-compatible wrapper for chunked subject loading."""
        return self.load_subject_data(subject_id, for_training=for_training, use_chunked=True)
