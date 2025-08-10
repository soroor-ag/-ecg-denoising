#!/usr/bin/env python3
"""
Evaluation script for ECG Denoiser model.

This script evaluates trained models on test data and generates comprehensive
results including denoising performance, visualizations, and metrics.
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.fft import fft, fftfreq
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.ecg_denoiser import ECGDenoiser, ECGDenoiserLight
from src.utils.data_loader import SyntheticECGGenerator, create_data_loaders
from src.preprocessing.signal_processing import ECGSignalProcessor, NoiseSimulator


class ECGEvaluator:
    """
    Evaluator class for ECG denoising models.
    
    This class provides comprehensive evaluation of trained models including
    performance metrics, signal quality analysis, and visualization.
    """
    
    def __init__(self, model_path: str, config: dict):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to the trained model checkpoint
            config: Evaluation configuration dictionary
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self._load_model(model_path)
        
        # Initialize components
        self._initialize_components()
        
        # Results storage
        self.results = {}
        
    def _load_model(self, model_path: str):
        """Load the trained model."""
        print(f"Loading model from {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model configuration
        model_config = checkpoint.get('config', {})
        model_type = model_config.get('model_type', 'full')
        
        # Initialize model
        if model_type == 'full':
            self.model = ECGDenoiser(
                input_channels=model_config.get('input_channels', 1),
                initial_filters=model_config.get('initial_filters', 64)
            )
        elif model_type == 'light':
            self.model = ECGDenoiserLight(
                input_channels=model_config.get('input_channels', 1),
                initial_filters=model_config.get('initial_filters', 32)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded successfully: {model_type}")
        print(f"Device: {self.device}")
        
        # Store training history if available
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_snrs = checkpoint.get('train_snrs', [])
        self.val_snrs = checkpoint.get('val_snrs', [])
    
    def _initialize_components(self):
        """Initialize signal processing components."""
        self.signal_processor = ECGSignalProcessor(
            sampling_rate=self.config.get('sampling_rate', 360)
        )
        self.noise_simulator = NoiseSimulator(
            sampling_rate=self.config.get('sampling_rate', 360)
        )
        self.ecg_generator = SyntheticECGGenerator(
            sampling_rate=self.config.get('sampling_rate', 360),
            duration=self.config.get('signal_duration', 10.0)
        )
    
    def generate_test_data(self, num_signals: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Generate test data with various noise levels."""
        print(f"Generating {num_signals} test signals...")
        
        # Generate clean signals
        clean_signals, _ = self.ecg_generator.generate_dataset(
            num_signals=num_signals
        )
        
        # Add different noise levels
        noise_levels = np.linspace(10, 25, num_signals)  # SNR from 10 to 25 dB
        noisy_signals = []
        
        for i, clean_signal in enumerate(clean_signals):
            clean_flat = clean_signal.flatten()
            
            # Add composite noise
            noisy_flat = self.noise_simulator.add_composite_noise(
                clean_flat,
                noise_types=['baseline_wander', 'muscle_artifacts', 
                           'electrode_motion', 'power_line_interference'],
                baseline_wander={'amplitude': 0.1, 'frequency': 0.1},
                muscle_artifacts={'amplitude': 0.05, 'frequency_range': (20, 100)},
                electrode_motion={'amplitude': 0.1, 'duration': 0.5},
                power_line_interference={'amplitude': 0.03, 'frequency': 50.0}
            )
            
            # Add white noise to achieve target SNR
            target_snr = noise_levels[i]
            noisy_flat = self.noise_simulator.add_white_noise(noisy_flat, target_snr)
            
            noisy_signal = noisy_flat.reshape(1, -1)
            noisy_signals.append(noisy_signal)
        
        return clean_signals, np.array(noisy_signals)
    
    def evaluate_model(self, clean_signals: np.ndarray, 
                      noisy_signals: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance on test data."""
        print("Evaluating model performance...")
        
        self.model.eval()
        
        # Metrics storage
        snr_improvements = []
        mse_values = []
        correlation_values = []
        processing_times = []
        
        with torch.no_grad():
            for i in range(len(clean_signals)):
                # Prepare input
                noisy_tensor = torch.FloatTensor(noisy_signals[i:i+1]).to(self.device)
                clean_signal = clean_signals[i].flatten()
                
                # Time the processing
                start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
                
                if start_time:
                    start_time.record()
                
                # Denoise
                denoised_tensor = self.model(noisy_tensor)
                denoised_signal = denoised_tensor.cpu().numpy().flatten()
                
                if end_time:
                    end_time.record()
                    torch.cuda.synchronize()
                    processing_time = start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
                else:
                    processing_time = 0.0
                
                # Compute metrics
                snr_improvement = self.signal_processor.compute_snr(clean_signal, denoised_signal)
                mse = self.signal_processor.compute_mse(clean_signal, denoised_signal)
                correlation = self.signal_processor.compute_correlation(clean_signal, denoised_signal)
                
                # Store results
                snr_improvements.append(snr_improvement)
                mse_values.append(mse)
                correlation_values.append(correlation)
                processing_times.append(processing_time)
                
                # Progress update
                if (i + 1) % 20 == 0:
                    print(f"Processed {i + 1}/{len(clean_signals)} signals")
        
        # Compute summary statistics
        results = {
            'snr_improvement_mean': np.mean(snr_improvements),
            'snr_improvement_std': np.std(snr_improvements),
            'snr_improvement_min': np.min(snr_improvements),
            'snr_improvement_max': np.max(snr_improvements),
            'mse_mean': np.mean(mse_values),
            'mse_std': np.std(mse_values),
            'correlation_mean': np.mean(correlation_values),
            'correlation_std': np.std(correlation_values),
            'processing_time_mean': np.mean(processing_times),
            'processing_time_std': np.std(processing_times),
            'num_signals': len(clean_signals)
        }
        
        # Store detailed results
        self.results['detailed'] = {
            'snr_improvements': snr_improvements,
            'mse_values': mse_values,
            'correlation_values': correlation_values,
            'processing_times': processing_times
        }
        
        self.results['summary'] = results
        
        return results
    
    def create_visualizations(self, clean_signals: np.ndarray, 
                            noisy_signals: np.ndarray,
                            output_dir: str = 'results/plots'):
        """Create comprehensive visualizations."""
        print("Creating visualizations...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Select sample signals for visualization
        num_samples = min(5, len(clean_signals))
        sample_indices = np.linspace(0, len(clean_signals)-1, num_samples, dtype=int)
        
        # 1. Signal comparison plots
        self._plot_signal_comparison(clean_signals, noisy_signals, sample_indices, output_dir)
        
        # 2. Performance metrics plots
        self._plot_performance_metrics(output_dir)
        
        # 3. Frequency domain analysis
        self._plot_frequency_analysis(clean_signals, noisy_signals, sample_indices, output_dir)
        
        # 4. SNR improvement distribution
        self._plot_snr_distribution(output_dir)
        
        # 5. Training history (if available)
        if self.train_losses and self.val_losses:
            self._plot_training_history(output_dir)
    
    def _plot_signal_comparison(self, clean_signals: np.ndarray, 
                               noisy_signals: np.ndarray,
                               sample_indices: np.ndarray,
                               output_dir: str):
        """Plot signal comparison for sample signals."""
        fig, axes = plt.subplots(len(sample_indices), 1, figsize=(15, 3*len(sample_indices)))
        
        if len(sample_indices) == 1:
            axes = [axes]
        
        for i, idx in enumerate(sample_indices):
            clean_signal = clean_signals[idx].flatten()
            noisy_signal = noisy_signals[idx].flatten()
            
            # Denoise
            with torch.no_grad():
                noisy_tensor = torch.FloatTensor(noisy_signals[idx:idx+1]).to(self.device)
                denoised_tensor = self.model(noisy_tensor)
                denoised_signal = denoised_tensor.cpu().numpy().flatten()
            
            # Create time axis
            time = np.arange(len(clean_signal)) / self.config.get('sampling_rate', 360)
            
            # Plot
            axes[i].plot(time, clean_signal, 'b-', label='Clean', linewidth=1.5)
            axes[i].plot(time, noisy_signal, 'r-', label='Noisy', linewidth=1, alpha=0.7)
            axes[i].plot(time, denoised_signal, 'g-', label='Denoised', linewidth=1.5)
            
            axes[i].set_title(f'Sample Signal {i+1}')
            axes[i].set_xlabel('Time (s)')
            axes[i].set_ylabel('Amplitude')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'signal_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Signal comparison plots saved")
    
    def _plot_performance_metrics(self, output_dir: str):
        """Plot performance metrics."""
        if 'detailed' not in self.results:
            return
        
        detailed = self.results['detailed']
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # SNR improvement histogram
        ax1.hist(detailed['snr_improvements'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax1.set_title('SNR Improvement Distribution')
        ax1.set_xlabel('SNR Improvement (dB)')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)
        
        # MSE histogram
        ax2.hist(detailed['mse_values'], bins=20, alpha=0.7, color='red', edgecolor='black')
        ax2.set_title('MSE Distribution')
        ax2.set_xlabel('MSE')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # Correlation histogram
        ax3.hist(detailed['correlation_values'], bins=20, alpha=0.7, color='green', edgecolor='black')
        ax3.set_title('Correlation Distribution')
        ax3.set_xlabel('Correlation')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        # Processing time histogram
        ax4.hist(detailed['processing_times'], bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax4.set_title('Processing Time Distribution')
        ax4.set_xlabel('Processing Time (s)')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Performance metrics plots saved")
    
    def _plot_frequency_analysis(self, clean_signals: np.ndarray, 
                                noisy_signals: np.ndarray,
                                sample_indices: np.ndarray,
                                output_dir: str):
        """Plot frequency domain analysis."""
        fig, axes = plt.subplots(len(sample_indices), 1, figsize=(15, 3*len(sample_indices)))
        
        if len(sample_indices) == 1:
            axes = [axes]
        
        sampling_rate = self.config.get('sampling_rate', 360)
        
        for i, idx in enumerate(sample_indices):
            clean_signal = clean_signals[idx].flatten()
            noisy_signal = noisy_signals[idx].flatten()
            
            # Denoise
            with torch.no_grad():
                noisy_tensor = torch.FloatTensor(noisy_signals[idx:idx+1]).to(self.device)
                denoised_tensor = self.model(noisy_tensor)
                denoised_signal = denoised_tensor.cpu().numpy().flatten()
            
            # Compute FFT
            freqs = fftfreq(len(clean_signal), 1/sampling_rate)
            clean_fft = np.abs(fft(clean_signal))
            noisy_fft = np.abs(fft(noisy_signal))
            denoised_fft = np.abs(fft(denoised_signal))
            
            # Plot only positive frequencies
            pos_freqs = freqs[:len(freqs)//2]
            clean_fft_pos = clean_fft[:len(clean_fft)//2]
            noisy_fft_pos = noisy_fft[:len(noisy_fft)//2]
            denoised_fft_pos = denoised_fft[:len(denoised_fft)//2]
            
            axes[i].semilogy(pos_freqs, clean_fft_pos, 'b-', label='Clean', linewidth=1.5)
            axes[i].semilogy(pos_freqs, noisy_fft_pos, 'r-', label='Noisy', linewidth=1, alpha=0.7)
            axes[i].semilogy(pos_freqs, denoised_fft_pos, 'g-', label='Denoised', linewidth=1.5)
            
            axes[i].set_title(f'Frequency Domain - Sample {i+1}')
            axes[i].set_xlabel('Frequency (Hz)')
            axes[i].set_ylabel('Magnitude')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim(0, 100)  # Focus on ECG frequency range
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'frequency_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Frequency analysis plots saved")
    
    def _plot_snr_distribution(self, output_dir: str):
        """Plot SNR improvement distribution."""
        if 'detailed' not in self.results:
            return
        
        detailed = self.results['detailed']
        
        plt.figure(figsize=(12, 8))
        
        # Create violin plot
        data = [detailed['snr_improvements']]
        violin_parts = plt.violinplot(data, positions=[1], showmeans=True)
        
        # Customize violin plot
        violin_parts['bodies'][0].set_facecolor('lightblue')
        violin_parts['bodies'][0].set_alpha(0.7)
        violin_parts['cmeans'].set_color('red')
        violin_parts['cmeans'].set_linewidth(2)
        
        plt.title('SNR Improvement Distribution', fontsize=16)
        plt.ylabel('SNR Improvement (dB)', fontsize=14)
        plt.xticks([1], ['Model Performance'])
        plt.grid(True, alpha=0.3)
        
        # Add statistics text
        mean_snr = np.mean(detailed['snr_improvements'])
        std_snr = np.std(detailed['snr_improvements'])
        plt.text(0.7, 0.9, f'Mean: {mean_snr:.2f} dB\nStd: {std_snr:.2f} dB', 
                transform=plt.gca().transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'snr_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("SNR distribution plot saved")
    
    def _plot_training_history(self, output_dir: str):
        """Plot training history."""
        if not self.train_losses or not self.val_losses:
            return
        
        epochs = range(1, len(self.train_losses) + 1)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training and validation loss
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Training and validation SNR
        if self.train_snrs and self.val_snrs:
            ax2.plot(epochs, self.train_snrs, 'b-', label='Training SNR')
            ax2.plot(epochs, self.val_snrs, 'r-', label='Validation SNR')
            ax2.set_title('Training and Validation SNR')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('SNR (dB)')
            ax2.legend()
            ax2.grid(True)
        
        # Loss ratio
        loss_ratio = [t/v if v > 0 else 0 for t, v in zip(self.train_losses, self.val_losses)]
        ax3.plot(epochs, loss_ratio, 'g-', label='Train/Val Loss Ratio')
        ax3.set_title('Training/Validation Loss Ratio')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Ratio')
        ax3.legend()
        ax3.grid(True)
        
        # SNR difference
        if self.train_snrs and self.val_snrs:
            snr_diff = [t - v for t, v in zip(self.train_snrs, self.val_snrs)]
            ax4.plot(epochs, snr_diff, 'm-', label='Train-Val SNR Difference')
            ax4.set_title('Training-Validation SNR Difference')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('SNR Difference (dB)')
            ax4.legend()
            ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Training history plot saved")
    
    def save_results(self, output_dir: str = 'results'):
        """Save evaluation results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save summary results
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Evaluation results saved to {results_path}")
        
        # Print summary
        if 'summary' in self.results:
            summary = self.results['summary']
            print("\n" + "="*50)
            print("EVALUATION SUMMARY")
            print("="*50)
            print(f"Number of signals: {summary['num_signals']}")
            print(f"SNR Improvement: {summary['snr_improvement_mean']:.2f} ± {summary['snr_improvement_std']:.2f} dB")
            print(f"MSE: {summary['mse_mean']:.6f} ± {summary['mse_std']:.6f}")
            print(f"Correlation: {summary['correlation_mean']:.4f} ± {summary['correlation_std']:.4f}")
            print(f"Processing Time: {summary['processing_time_mean']:.4f} ± {summary['processing_time_std']:.4f} s")
            print("="*50)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Evaluate ECG Denoiser')
    
    # Model parameters
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    
    # Evaluation parameters
    parser.add_argument('--num_test_signals', type=int, default=100,
                       help='Number of test signals to generate')
    parser.add_argument('--sampling_rate', type=int, default=360,
                       help='Sampling rate in Hz')
    parser.add_argument('--signal_duration', type=float, default=10.0,
                       help='Signal duration in seconds')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Create config dictionary
    config = vars(args)
    
    # Create evaluator and run evaluation
    evaluator = ECGEvaluator(args.model_path, config)
    
    # Generate test data
    clean_signals, noisy_signals = evaluator.generate_test_data(args.num_test_signals)
    
    # Evaluate model
    results = evaluator.evaluate_model(clean_signals, noisy_signals)
    
    # Create visualizations
    evaluator.create_visualizations(clean_signals, noisy_signals, 
                                   os.path.join(args.output_dir, 'plots'))
    
    # Save results
    evaluator.save_results(args.output_dir)


if __name__ == "__main__":
    main()
