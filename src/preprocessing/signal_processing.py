import numpy as np
import scipy.signal as signal
import scipy.fft as fft
from scipy import ndimage
from typing import Tuple, Optional, Union
import warnings


class ECGSignalProcessor:
    """
    Comprehensive ECG signal processing utilities.
    
    This class provides advanced signal processing techniques specifically designed
    for ECG signals, including preprocessing, noise simulation, and filtering.
    """
    
    def __init__(self, sampling_rate: int = 360):
        """
        Initialize the ECG signal processor.
        
        Args:
            sampling_rate: Sampling rate of the ECG signal in Hz
        """
        self.sampling_rate = sampling_rate
        self.nyquist = sampling_rate / 2
        
        # ECG frequency bands
        self.ecg_low = 0.5    # Hz
        self.ecg_high = 40.0  # Hz
        
        # Power line frequency (can be 50 or 60 Hz)
        self.power_line_freq = 50.0 if sampling_rate <= 100 else 60.0
    
    def remove_baseline_wander(self, signal_data: np.ndarray, 
                              method: str = 'polynomial') -> np.ndarray:
        """
        Remove baseline wander from ECG signal.
        
        Args:
            signal_data: Input ECG signal
            method: Method for baseline removal ('polynomial', 'wavelet', 'median')
            
        Returns:
            Signal with baseline wander removed
        """
        if method == 'polynomial':
            return self._remove_baseline_polynomial(signal_data)
        elif method == 'wavelet':
            return self._remove_baseline_wavelet(signal_data)
        elif method == 'median':
            return self._remove_baseline_median(signal_data)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _remove_baseline_polynomial(self, signal_data: np.ndarray) -> np.ndarray:
        """Remove baseline using polynomial fitting."""
        # Create time array
        time = np.arange(len(signal_data)) / self.sampling_rate
        
        # Fit polynomial to the signal
        # Use a low-degree polynomial to avoid overfitting
        degree = min(3, len(signal_data) // 100)
        if degree < 1:
            degree = 1
            
        coeffs = np.polyfit(time, signal_data, degree)
        baseline = np.polyval(coeffs, time)
        
        return signal_data - baseline
    
    def _remove_baseline_wavelet(self, signal_data: np.ndarray) -> np.ndarray:
        """Remove baseline using wavelet decomposition."""
        try:
            import pywt
            # Decompose signal using wavelet
            coeffs = pywt.wavedec(signal_data, 'db4', level=8)
            
            # Zero out the approximation coefficients (lowest frequency components)
            coeffs[0] = np.zeros_like(coeffs[0])
            
            # Reconstruct signal
            return pywt.waverec(coeffs, 'db4')
        except ImportError:
            warnings.warn("PyWavelets not available, falling back to polynomial method")
            return self._remove_baseline_polynomial(signal_data)
    
    def _remove_baseline_median(self, signal_data: np.ndarray) -> np.ndarray:
        """Remove baseline using median filtering."""
        # Use a large window for baseline estimation
        window_size = int(0.2 * self.sampling_rate)  # 200ms window
        if window_size % 2 == 0:
            window_size += 1
            
        baseline = ndimage.median_filter(signal_data, size=window_size)
        return signal_data - baseline
    
    def apply_bandpass_filter(self, signal_data: np.ndarray, 
                            low_freq: Optional[float] = None,
                            high_freq: Optional[float] = None,
                            filter_type: str = 'butterworth') -> np.ndarray:
        """
        Apply bandpass filter to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            low_freq: Lower cutoff frequency (Hz)
            high_freq: Upper cutoff frequency (Hz)
            filter_type: Type of filter ('butterworth', 'chebyshev', 'elliptic')
            
        Returns:
            Filtered signal
        """
        if low_freq is None:
            low_freq = self.ecg_low
        if high_freq is None:
            high_freq = self.ecg_high
            
        # Ensure frequencies are within Nyquist limit
        low_freq = max(low_freq, 0.1)
        high_freq = min(high_freq, self.nyquist - 1)
        
        if filter_type == 'butterworth':
            return self._apply_butterworth_filter(signal_data, low_freq, high_freq)
        elif filter_type == 'chebyshev':
            return self._apply_chebyshev_filter(signal_data, low_freq, high_freq)
        elif filter_type == 'elliptic':
            return self._apply_elliptic_filter(signal_data, low_freq, high_freq)
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
    
    def _apply_butterworth_filter(self, signal_data: np.ndarray, 
                                low_freq: float, high_freq: float) -> np.ndarray:
        """Apply Butterworth bandpass filter."""
        # Design filter
        low_norm = low_freq / self.nyquist
        high_norm = high_freq / self.nyquist
        
        b, a = signal.butter(4, [low_norm, high_norm], btype='band')
        
        # Apply filter
        filtered = signal.filtfilt(b, a, signal_data)
        return filtered
    
    def _apply_chebyshev_filter(self, signal_data: np.ndarray, 
                               low_freq: float, high_freq: float) -> np.ndarray:
        """Apply Chebyshev bandpass filter."""
        low_norm = low_freq / self.nyquist
        high_norm = high_freq / self.nyquist
        
        b, a = signal.cheby1(4, 1, [low_norm, high_norm], btype='band')
        
        filtered = signal.filtfilt(b, a, signal_data)
        return filtered
    
    def _apply_elliptic_filter(self, signal_data: np.ndarray, 
                              low_freq: float, high_freq: float) -> np.ndarray:
        """Apply elliptic bandpass filter."""
        low_norm = low_freq / self.nyquist
        high_norm = high_freq / self.nyquist
        
        b, a = signal.ellip(4, 1, 40, [low_norm, high_norm], btype='band')
        
        filtered = signal.filtfilt(b, a, signal_data)
        return filtered
    
    def remove_power_line_interference(self, signal_data: np.ndarray, 
                                     notch_freq: Optional[float] = None) -> np.ndarray:
        """
        Remove power line interference using notch filter.
        
        Args:
            signal_data: Input ECG signal
            notch_freq: Notch frequency (Hz), defaults to power line frequency
            
        Returns:
            Signal with power line interference removed
        """
        if notch_freq is None:
            notch_freq = self.power_line_freq
            
        # Design notch filter
        quality_factor = 30.0  # Higher Q for sharper notch
        b, a = signal.iirnotch(notch_freq, quality_factor, self.sampling_rate)
        
        # Apply filter
        filtered = signal.filtfilt(b, a, signal_data)
        return filtered
    
    def normalize_signal(self, signal_data: np.ndarray, 
                        method: str = 'zscore') -> np.ndarray:
        """
        Normalize ECG signal.
        
        Args:
            signal_data: Input ECG signal
            method: Normalization method ('zscore', 'minmax', 'robust')
            
        Returns:
            Normalized signal
        """
        if method == 'zscore':
            return (signal_data - np.mean(signal_data)) / np.std(signal_data)
        elif method == 'minmax':
            return (signal_data - np.min(signal_data)) / (np.max(signal_data) - np.min(signal_data))
        elif method == 'robust':
            median = np.median(signal_data)
            mad = np.median(np.abs(signal_data - median))
            return (signal_data - median) / (1.4826 * mad)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def segment_signal(self, signal_data: np.ndarray, 
                      segment_length: int = 1000,
                      overlap: float = 0.5) -> np.ndarray:
        """
        Segment ECG signal into overlapping windows.
        
        Args:
            signal_data: Input ECG signal
            segment_length: Length of each segment
            overlap: Overlap ratio between segments (0-1)
            
        Returns:
            Array of signal segments
        """
        step = int(segment_length * (1 - overlap))
        segments = []
        
        for i in range(0, len(signal_data) - segment_length + 1, step):
            segment = signal_data[i:i + segment_length]
            segments.append(segment)
        
        return np.array(segments)
    
    def compute_snr(self, clean_signal: np.ndarray, 
                   noisy_signal: np.ndarray) -> float:
        """
        Compute Signal-to-Noise Ratio.
        
        Args:
            clean_signal: Clean reference signal
            noisy_signal: Noisy signal
            
        Returns:
            SNR in dB
        """
        noise = noisy_signal - clean_signal
        signal_power = np.mean(clean_signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr
    
    def compute_mse(self, clean_signal: np.ndarray, 
                   denoised_signal: np.ndarray) -> float:
        """
        Compute Mean Squared Error.
        
        Args:
            clean_signal: Clean reference signal
            denoised_signal: Denoised signal
            
        Returns:
            MSE value
        """
        return np.mean((clean_signal - denoised_signal) ** 2)
    
    def compute_correlation(self, clean_signal: np.ndarray, 
                          denoised_signal: np.ndarray) -> float:
        """
        Compute correlation coefficient.
        
        Args:
            clean_signal: Clean reference signal
            denoised_signal: Denoised signal
            
        Returns:
            Correlation coefficient (-1 to 1)
        """
        return np.corrcoef(clean_signal, denoised_signal)[0, 1]


class NoiseSimulator:
    """
    Simulate realistic noise for ECG signals.
    
    This class generates various types of noise commonly found in ECG recordings
    for training and testing denoising algorithms.
    """
    
    def __init__(self, sampling_rate: int = 360):
        """
        Initialize the noise simulator.
        
        Args:
            sampling_rate: Sampling rate of the ECG signal in Hz
        """
        self.sampling_rate = sampling_rate
        self.nyquist = sampling_rate / 2
    
    def add_baseline_wander(self, signal_data: np.ndarray, 
                           amplitude: float = 0.1,
                           frequency: float = 0.1) -> np.ndarray:
        """
        Add baseline wander to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            amplitude: Amplitude of baseline wander (fraction of signal range)
            frequency: Frequency of baseline wander (Hz)
            
        Returns:
            Signal with baseline wander added
        """
        signal_range = np.max(signal_data) - np.min(signal_data)
        baseline_amplitude = amplitude * signal_range
        
        # Generate baseline wander
        time = np.arange(len(signal_data)) / self.sampling_rate
        baseline = baseline_amplitude * np.sin(2 * np.pi * frequency * time)
        
        # Add some random variation
        baseline += 0.1 * baseline_amplitude * np.random.randn(len(signal_data))
        
        return signal_data + baseline
    
    def add_muscle_artifacts(self, signal_data: np.ndarray, 
                            amplitude: float = 0.05,
                            frequency_range: Tuple[float, float] = (20, 100)) -> np.ndarray:
        """
        Add muscle artifacts to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            amplitude: Amplitude of muscle artifacts (fraction of signal range)
            frequency_range: Frequency range for muscle artifacts (Hz)
            
        Returns:
            Signal with muscle artifacts added
        """
        signal_range = np.max(signal_data) - np.min(signal_data)
        artifact_amplitude = amplitude * signal_range
        
        # Generate muscle artifacts
        time = np.arange(len(signal_data)) / self.sampling_rate
        
        # Multiple frequency components
        artifacts = np.zeros_like(signal_data)
        for freq in np.linspace(frequency_range[0], frequency_range[1], 10):
            artifacts += artifact_amplitude * np.sin(2 * np.pi * freq * time + 
                                                   np.random.uniform(0, 2*np.pi))
        
        # Add random amplitude modulation
        modulation = 1 + 0.5 * np.sin(2 * np.pi * 0.5 * time)
        artifacts *= modulation
        
        return signal_data + artifacts
    
    def add_electrode_motion(self, signal_data: np.ndarray, 
                           amplitude: float = 0.1,
                           duration: float = 0.5) -> np.ndarray:
        """
        Add electrode motion artifacts to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            amplitude: Amplitude of motion artifacts (fraction of signal range)
            duration: Duration of motion artifacts (seconds)
            
        Returns:
            Signal with electrode motion artifacts added
        """
        signal_range = np.max(signal_data) - np.min(signal_data)
        motion_amplitude = amplitude * signal_range
        
        # Generate random motion events
        motion_duration_samples = int(duration * self.sampling_rate)
        num_events = max(1, len(signal_data) // (motion_duration_samples * 10))
        
        artifacts = np.zeros_like(signal_data)
        
        for _ in range(num_events):
            # Random start position
            start_idx = np.random.randint(0, len(signal_data) - motion_duration_samples)
            
            # Generate motion artifact (step function with decay)
            motion = motion_amplitude * np.exp(-np.arange(motion_duration_samples) / 
                                             (motion_duration_samples / 3))
            
            # Add random sign
            if np.random.random() > 0.5:
                motion = -motion
                
            artifacts[start_idx:start_idx + motion_duration_samples] += motion
        
        return signal_data + artifacts
    
    def add_power_line_interference(self, signal_data: np.ndarray, 
                                  amplitude: float = 0.03,
                                  frequency: float = 50.0) -> np.ndarray:
        """
        Add power line interference to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            amplitude: Amplitude of interference (fraction of signal range)
            frequency: Frequency of interference (Hz)
            
        Returns:
            Signal with power line interference added
        """
        signal_range = np.max(signal_data) - np.min(signal_data)
        interference_amplitude = amplitude * signal_range
        
        # Generate power line interference
        time = np.arange(len(signal_data)) / self.sampling_rate
        interference = interference_amplitude * np.sin(2 * np.pi * frequency * time)
        
        # Add harmonics
        for harmonic in [2, 3]:
            interference += (interference_amplitude / harmonic) * np.sin(2 * np.pi * 
                                                                      harmonic * frequency * time)
        
        return signal_data + interference
    
    def add_white_noise(self, signal_data: np.ndarray, 
                       snr_db: float = 20.0) -> np.ndarray:
        """
        Add white Gaussian noise to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            snr_db: Signal-to-noise ratio in dB
            
        Returns:
            Signal with white noise added
        """
        signal_power = np.mean(signal_data ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise_std = np.sqrt(noise_power)
        
        noise = noise_std * np.random.randn(len(signal_data))
        return signal_data + noise
    
    def add_composite_noise(self, signal_data: np.ndarray, 
                           noise_types: Optional[list] = None,
                           **kwargs) -> np.ndarray:
        """
        Add multiple types of noise to ECG signal.
        
        Args:
            signal_data: Input ECG signal
            noise_types: List of noise types to add
            **kwargs: Parameters for individual noise types
            
        Returns:
            Signal with composite noise added
        """
        if noise_types is None:
            noise_types = ['baseline_wander', 'muscle_artifacts', 
                          'electrode_motion', 'power_line_interference']
        
        noisy_signal = signal_data.copy()
        
        for noise_type in noise_types:
            if noise_type == 'baseline_wander':
                noisy_signal = self.add_baseline_wander(noisy_signal, 
                                                      **kwargs.get('baseline_wander', {}))
            elif noise_type == 'muscle_artifacts':
                noisy_signal = self.add_muscle_artifacts(noisy_signal, 
                                                       **kwargs.get('muscle_artifacts', {}))
            elif noise_type == 'electrode_motion':
                noisy_signal = self.add_electrode_motion(noisy_signal, 
                                                       **kwargs.get('electrode_motion', {}))
            elif noise_type == 'power_line_interference':
                noisy_signal = self.add_power_line_interference(noisy_signal, 
                                                             **kwargs.get('power_line_interference', {}))
            elif noise_type == 'white_noise':
                noisy_signal = self.add_white_noise(noisy_signal, 
                                                  **kwargs.get('white_noise', {}))
        
        return noisy_signal


if __name__ == "__main__":
    # Test the signal processor
    processor = ECGSignalProcessor(sampling_rate=360)
    noise_sim = NoiseSimulator(sampling_rate=360)
    
    # Create test signal
    t = np.linspace(0, 10, 3600)  # 10 seconds at 360 Hz
    test_signal = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 5 * t)
    
    # Test preprocessing
    filtered = processor.apply_bandpass_filter(test_signal)
    normalized = processor.normalize_signal(filtered)
    
    # Test noise simulation
    noisy = noise_sim.add_composite_noise(normalized)
    
    # Test metrics
    snr = processor.compute_snr(normalized, noisy)
    mse = processor.compute_mse(normalized, noisy)
    corr = processor.compute_correlation(normalized, noisy)
    
    print(f"Original signal length: {len(test_signal)}")
    print(f"SNR: {snr:.2f} dB")
    print(f"MSE: {mse:.6f}")
    print(f"Correlation: {corr:.4f}")
