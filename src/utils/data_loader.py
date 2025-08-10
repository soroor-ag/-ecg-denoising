import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import pickle
from typing import Tuple, Optional, List, Dict, Any
import warnings


class ECGDataset(Dataset):
    """
    Custom Dataset for ECG signals.
    
    This dataset handles both synthetic and real ECG data, providing
    clean and noisy signal pairs for training denoising models.
    """
    
    def __init__(self, signals: np.ndarray, targets: np.ndarray, 
                 transform: Optional[callable] = None):
        """
        Initialize the ECG dataset.
        
        Args:
            signals: Input noisy signals (batch_size, channels, signal_length)
            targets: Target clean signals (batch_size, channels, signal_length)
            transform: Optional transform to apply to signals
        """
        self.signals = signals
        self.targets = targets
        self.transform = transform
        
        # Validate data
        assert len(signals) == len(targets), "Signals and targets must have same length"
        assert signals.shape[1:] == targets.shape[1:], "Signals and targets must have same shape"
    
    def __len__(self) -> int:
        return len(self.signals)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        signal = self.signals[idx]
        target = self.targets[idx]
        
        # Convert to torch tensors
        signal = torch.FloatTensor(signal)
        target = torch.FloatTensor(target)
        
        # Apply transform if specified
        if self.transform:
            signal = self.transform(signal)
            target = self.transform(target)
        
        return signal, target


class SyntheticECGGenerator:
    """
    Generate synthetic ECG signals for training and testing.
    
    This class creates realistic ECG-like signals with various morphologies
    and heart rates, suitable for training denoising models.
    """
    
    def __init__(self, sampling_rate: int = 360, duration: float = 10.0):
        """
        Initialize the synthetic ECG generator.
        
        Args:
            sampling_rate: Sampling rate in Hz
            duration: Duration of each signal in seconds
        """
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.signal_length = int(sampling_rate * duration)
        
        # ECG parameters
        self.heart_rate_range = (60, 120)  # BPM
        self.qrs_duration = 0.08  # seconds
        self.qt_interval = 0.4    # seconds
        
    def generate_ecg_beat(self, heart_rate: float) -> np.ndarray:
        """
        Generate a single ECG beat.
        
        Args:
            heart_rate: Heart rate in BPM
            
        Returns:
            Single ECG beat signal
        """
        # Calculate beat duration
        beat_duration = 60.0 / heart_rate  # seconds
        beat_samples = int(beat_duration * self.sampling_rate)
        
        # Create time array for one beat
        t = np.linspace(0, beat_duration, beat_samples)
        
        # Generate ECG components
        # P wave (atrial depolarization)
        p_wave = 0.25 * np.exp(-((t - 0.1) / 0.02) ** 2)
        
        # QRS complex (ventricular depolarization)
        qrs_start = 0.15
        qrs_samples = int(self.qrs_duration * self.sampling_rate)
        
        # Q wave (negative)
        q_wave = -0.1 * np.exp(-((t - qrs_start) / 0.01) ** 2)
        
        # R wave (positive, main peak)
        r_wave = 1.0 * np.exp(-((t - (qrs_start + 0.02)) / 0.015) ** 2)
        
        # S wave (negative)
        s_wave = -0.3 * np.exp(-((t - (qrs_start + 0.04)) / 0.02) ** 2)
        
        # T wave (ventricular repolarization)
        t_wave = 0.35 * np.exp(-((t - (qrs_start + 0.15)) / 0.05) ** 2)
        
        # Combine all waves
        ecg_beat = p_wave + q_wave + r_wave + s_wave + t_wave
        
        # Normalize
        ecg_beat = ecg_beat / np.max(np.abs(ecg_beat))
        
        return ecg_beat
    
    def generate_ecg_signal(self, heart_rate: Optional[float] = None,
                           add_variability: bool = True) -> np.ndarray:
        """
        Generate a complete ECG signal.
        
        Args:
            heart_rate: Heart rate in BPM (random if None)
            add_variability: Whether to add heart rate variability
            
        Returns:
            Complete ECG signal
        """
        if heart_rate is None:
            heart_rate = np.random.uniform(*self.heart_rate_range)
        
        # Calculate number of beats
        num_beats = int(self.duration * heart_rate / 60.0)
        
        # Generate signal
        signal = np.zeros(self.signal_length)
        
        if add_variability:
            # Add heart rate variability (RR interval variation)
            rr_intervals = []
            for i in range(num_beats):
                # Add some randomness to RR intervals
                base_interval = 60.0 / heart_rate
                variability = np.random.normal(0, 0.02)  # 20ms standard deviation
                rr_intervals.append(base_interval + variability)
        else:
            rr_intervals = [60.0 / heart_rate] * num_beats
        
        # Place beats in the signal
        current_time = 0
        for i, rr_interval in enumerate(rr_intervals):
            if i == 0:
                # First beat starts at beginning
                start_sample = 0
            else:
                start_sample = int(current_time * self.sampling_rate)
            
            # Generate beat
            beat = self.generate_ecg_beat(heart_rate)
            beat_samples = len(beat)
            
            # Ensure we don't go out of bounds
            if start_sample + beat_samples > self.signal_length:
                break
            
            # Add beat to signal
            signal[start_sample:start_sample + beat_samples] = beat
            
            # Update time for next beat
            current_time += rr_interval
        
        return signal
    
    def generate_dataset(self, num_signals: int = 1000,
                        noise_levels: Optional[List[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a dataset of synthetic ECG signals.
        
        Args:
            num_signals: Number of signals to generate
            noise_levels: List of noise levels (SNR in dB) for each signal
            
        Returns:
            Tuple of (clean_signals, noisy_signals)
        """
        if noise_levels is None:
            noise_levels = [np.random.uniform(15, 25) for _ in range(num_signals)]
        
        clean_signals = []
        noisy_signals = []
        
        for i in range(num_signals):
            # Generate clean signal
            heart_rate = np.random.uniform(*self.heart_rate_range)
            clean_signal = self.generate_ecg_signal(heart_rate, add_variability=True)
            
            # Add noise
            snr_db = noise_levels[i] if i < len(noise_levels) else 20.0
            noisy_signal = self._add_noise(clean_signal, snr_db)
            
            # Reshape for model input (batch, channels, length)
            clean_signal = clean_signal.reshape(1, -1)
            noisy_signal = noisy_signal.reshape(1, -1)
            
            clean_signals.append(clean_signal)
            noisy_signals.append(noisy_signal)
        
        return np.array(clean_signals), np.array(noisy_signals)
    
    def _add_noise(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """Add white Gaussian noise to achieve target SNR."""
        signal_power = np.mean(signal ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise_std = np.sqrt(noise_power)
        
        noise = noise_std * np.random.randn(len(signal))
        return signal + noise


class RealECGLoader:
    """
    Load real ECG data from various formats.
    
    This class provides utilities to load ECG data from common formats
    like WFDB, CSV, or numpy arrays.
    """
    
    def __init__(self, data_dir: str):
        """
        Initialize the real ECG loader.
        
        Args:
            data_dir: Directory containing ECG data files
        """
        self.data_dir = data_dir
        self.supported_formats = ['.dat', '.hea', '.csv', '.npy', '.pkl']
    
    def load_wfdb_record(self, record_name: str, 
                        channel: int = 0) -> Tuple[np.ndarray, int]:
        """
        Load ECG record from WFDB format.
        
        Args:
            record_name: Name of the WFDB record
            channel: Channel index to load
            
        Returns:
            Tuple of (signal_data, sampling_rate)
        """
        try:
            import wfdb
            record = wfdb.rdrecord(os.path.join(self.data_dir, record_name))
            signal_data = record.p_signal[:, channel]
            sampling_rate = record.fs
            
            return signal_data, sampling_rate
        except ImportError:
            raise ImportError("WFDB package required for loading WFDB records")
        except Exception as e:
            raise RuntimeError(f"Error loading WFDB record: {e}")
    
    def load_csv_record(self, filename: str, 
                       column: int = 0, 
                       skip_rows: int = 1) -> np.ndarray:
        """
        Load ECG record from CSV file.
        
        Args:
            filename: Name of the CSV file
            column: Column index to load
            skip_rows: Number of rows to skip
            
        Returns:
            Signal data as numpy array
        """
        try:
            import pandas as pd
            filepath = os.path.join(self.data_dir, filename)
            data = pd.read_csv(filepath, skiprows=skip_rows)
            
            if column < len(data.columns):
                signal_data = data.iloc[:, column].values
            else:
                signal_data = data.iloc[:, 0].values
                
            return signal_data
        except ImportError:
            raise ImportError("Pandas required for loading CSV files")
        except Exception as e:
            raise RuntimeError(f"Error loading CSV file: {e}")
    
    def load_numpy_record(self, filename: str) -> np.ndarray:
        """
        Load ECG record from numpy file.
        
        Args:
            filename: Name of the numpy file
            
        Returns:
            Signal data as numpy array
        """
        filepath = os.path.join(self.data_dir, filename)
        try:
            return np.load(filepath)
        except Exception as e:
            raise RuntimeError(f"Error loading numpy file: {e}")
    
    def load_pickle_record(self, filename: str) -> Any:
        """
        Load ECG record from pickle file.
        
        Args:
            filename: Name of the pickle file
            
        Returns:
            Loaded data
        """
        filepath = os.path.join(self.data_dir, filename)
        try:
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"Error loading pickle file: {e}")
    
    def list_available_records(self) -> List[str]:
        """
        List available ECG records in the data directory.
        
        Returns:
            List of available record names
        """
        records = []
        for filename in os.listdir(self.data_dir):
            name, ext = os.path.splitext(filename)
            if ext.lower() in self.supported_formats:
                records.append(name)
        return records


def create_data_loaders(clean_signals: np.ndarray, 
                       noisy_signals: np.ndarray,
                       train_ratio: float = 0.7,
                       val_ratio: float = 0.15,
                       batch_size: int = 32,
                       shuffle: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        clean_signals: Clean signal data
        noisy_signals: Noisy signal data
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        batch_size: Batch size for data loaders
        shuffle: Whether to shuffle the data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Calculate split indices
    total_samples = len(clean_signals)
    train_end = int(total_samples * train_ratio)
    val_end = int(total_samples * (train_ratio + val_ratio))
    
    # Split data
    train_clean = clean_signals[:train_end]
    train_noisy = noisy_signals[:train_end]
    
    val_clean = clean_signals[train_end:val_end]
    val_noisy = noisy_signals[train_end:val_end]
    
    test_clean = clean_signals[val_end:]
    test_noisy = noisy_signals[val_end:]
    
    # Create datasets
    train_dataset = ECGDataset(train_noisy, train_clean)
    val_dataset = ECGDataset(val_noisy, val_clean)
    test_dataset = ECGDataset(test_noisy, test_clean)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=shuffle, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the synthetic ECG generator
    generator = SyntheticECGGenerator(sampling_rate=360, duration=10.0)
    
    # Generate a single signal
    clean_signal = generator.generate_ecg_signal(heart_rate=80, add_variability=True)
    print(f"Generated signal length: {len(clean_signal)}")
    print(f"Signal range: [{np.min(clean_signal):.3f}, {np.max(clean_signal):.3f}]")
    
    # Generate dataset
    clean_signals, noisy_signals = generator.generate_dataset(num_signals=100)
    print(f"Dataset shape: {clean_signals.shape}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        clean_signals, noisy_signals, batch_size=16
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test data loading
    for batch_idx, (noisy, clean) in enumerate(train_loader):
        print(f"Batch {batch_idx}: {noisy.shape} -> {clean.shape}")
        if batch_idx >= 2:  # Just show first few batches
            break
