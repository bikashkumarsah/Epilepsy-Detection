# import torch

# print("PyTorch CUDA available: ", torch.cuda.is_available())

# if torch.cuda.is_available():
#     print("PyTorch CUDA version: ", torch.version.cuda)
#     print("cuDNN enabled: ", torch.backends.cudnn.enabled)
#     print("cuDNN version: ", torch.backends.cudnn.version())
#     print("Number of CUDA devices: ", torch.cuda.device_count())
#     print("Current CUDA device name: ", torch.cuda.get_device_name(0)) # Get name of the first GPU
#     print("Current CUDA device properties:", torch.cuda.get_device_properties(0))
    
#     # Example of moving a tensor to GPU
#     x = torch.randn(3, 3).cuda()
#     print("\nTensor on GPU:\n", x)
#     print("Is tensor on GPU?", x.is_cuda)
# else:
#     print("CUDA is not available for PyTorch. Please check your installation.")
import mne

# 1. Load the EDF recording
edf_path = 'project\chb-mit-scalp-eeg-database-1.0.0\chb01\chb01_03.edf'  # path to your EDF file
raw = mne.io.read_raw_edf(edf_path, preload=True)
print(raw)
# Now `raw` contains your continuous EEG signals, channel names, sampling rate, etc.

# 2. Parse the .seizures file
seizure_path = 'project\chb-mit-scalp-eeg-database-1.0.0\chb01\chb01_03.edf.seizures'
seizure_events = []

with open(seizure_path, 'r') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        # CHB-MIT .seizures lines look like: "Start  End  Type"
        parts = line.split()
        # e.g. ['23.459', '29.972', 'start'] etc.
        if len(parts) >= 2:
            start_sec = float(parts[0])
            end_sec   = float(parts[1])
            seizure_events.append((start_sec, end_sec))

print("Found seizures at (sec):", seizure_events)

# 3. (Optional) Create MNE events array for seizure onsets
# MNE events need sample indices and integer event IDs.
sfreq = raw.info['sfreq']
mne_events = []
for idx, (t0, t1) in enumerate(seizure_events, start=1):
    sample = int(t0 * sfreq)
    # Use event ID 1 for “seizure start”
    mne_events.append([sample, 0, 1])

events_array = mne.array_to_events(mne_events)
print(events_array)
