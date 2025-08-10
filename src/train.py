#!/usr/bin/env python3
"""
Training script for ECG Denoiser model.

This script trains the encoder-decoder model on synthetic or real ECG data,
with comprehensive monitoring and checkpointing.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.ecg_denoiser import ECGDenoiser, ECGDenoiserLight
from src.utils.data_loader import SyntheticECGGenerator, create_data_loaders
from src.preprocessing.signal_processing import ECGSignalProcessor, NoiseSimulator


class ECGTrainer:
    """
    Trainer class for ECG denoising models.
    
    This class handles the complete training pipeline including data generation,
    model training, validation, and checkpointing.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create output directories
        self.output_dir = config.get('output_dir', 'results')
        self.model_dir = os.path.join(self.output_dir, 'models')
        self.plot_dir = os.path.join(self.output_dir, 'plots')
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)
        
        # Initialize components
        self._initialize_model()
        self._initialize_data()
        self._initialize_training()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_snrs = []
        self.val_snrs = []
        
    def _initialize_model(self):
        """Initialize the model and move to device."""
        model_type = self.config.get('model_type', 'full')
        
        if model_type == 'full':
            self.model = ECGDenoiser(
                input_channels=self.config.get('input_channels', 1),
                initial_filters=self.config.get('initial_filters', 64)
            )
        elif model_type == 'light':
            self.model = ECGDenoiserLight(
                input_channels=self.config.get('input_channels', 1),
                initial_filters=self.config.get('initial_filters', 32)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model = self.model.to(self.device)
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Model: {model_type}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Device: {self.device}")
    
    def _initialize_data(self):
        """Initialize data generators and loaders."""
        # Signal processor and noise simulator
        self.signal_processor = ECGSignalProcessor(
            sampling_rate=self.config.get('sampling_rate', 360)
        )
        self.noise_simulator = NoiseSimulator(
            sampling_rate=self.config.get('sampling_rate', 360)
        )
        
        # Synthetic ECG generator
        self.ecg_generator = SyntheticECGGenerator(
            sampling_rate=self.config.get('sampling_rate', 360),
            duration=self.config.get('signal_duration', 10.0)
        )
        
        # Generate or load data
        if self.config.get('use_synthetic_data', True):
            print("Generating synthetic ECG dataset...")
            clean_signals, noisy_signals = self._generate_synthetic_data()
        else:
            print("Loading real ECG data...")
            clean_signals, noisy_signals = self._load_real_data()
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader = create_data_loaders(
            clean_signals, noisy_signals,
            train_ratio=self.config.get('train_ratio', 0.7),
            val_ratio=self.config.get('val_ratio', 0.15),
            batch_size=self.config.get('batch_size', 32)
        )
        
        print(f"Data loaded: {len(clean_signals)} signals")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Validation batches: {len(self.val_loader)}")
        print(f"Test batches: {len(self.test_loader)}")
    
    def _generate_synthetic_data(self):
        """Generate synthetic ECG data with noise."""
        num_signals = self.config.get('num_signals', 1000)
        
        # Generate clean signals
        clean_signals, _ = self.ecg_generator.generate_dataset(
            num_signals=num_signals
        )
        
        # Add realistic noise to create noisy signals
        noisy_signals = []
        for i, clean_signal in enumerate(clean_signals):
            # Flatten for noise addition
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
            
            # Reshape back to (channels, length)
            noisy_signal = noisy_flat.reshape(1, -1)
            noisy_signals.append(noisy_signal)
        
        return clean_signals, np.array(noisy_signals)
    
    def _load_real_data(self):
        """Load real ECG data (placeholder for future implementation)."""
        # This would load real ECG data from files
        # For now, fall back to synthetic data
        print("Real data loading not implemented yet, using synthetic data")
        return self._generate_synthetic_data()
    
    def _initialize_training(self):
        """Initialize training components."""
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        optimizer_name = self.config.get('optimizer', 'adam')
        learning_rate = self.config.get('learning_rate', 0.001)
        
        if optimizer_name.lower() == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=self.config.get('weight_decay', 1e-5)
            )
        elif optimizer_name.lower() == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                momentum=self.config.get('momentum', 0.9),
                weight_decay=self.config.get('weight_decay', 1e-5)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Learning rate scheduler
        scheduler_name = self.config.get('scheduler', 'step')
        if scheduler_name == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('lr_step_size', 30),
                gamma=self.config.get('lr_gamma', 0.1)
            )
        elif scheduler_name == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('epochs', 100)
            )
        else:
            self.scheduler = None
        
        # Early stopping
        self.patience = self.config.get('patience', 20)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        print(f"Optimizer: {optimizer_name}")
        print(f"Learning rate: {learning_rate}")
        print(f"Scheduler: {scheduler_name}")
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_snr = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, (noisy, clean) in enumerate(progress_bar):
            # Move data to device
            noisy = noisy.to(self.device)
            clean = clean.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            denoised = self.model(noisy)
            
            # Compute loss
            loss = self.criterion(denoised, clean)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Compute SNR improvement
            with torch.no_grad():
                snr_improvement = self._compute_batch_snr(clean, denoised)
            
            # Update metrics
            total_loss += loss.item()
            total_snr += snr_improvement
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'SNR': f'{snr_improvement:.2f} dB'
            })
        
        avg_loss = total_loss / num_batches
        avg_snr = total_snr / num_batches
        
        return avg_loss, avg_snr
    
    def validate_epoch(self) -> Tuple[float, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        total_snr = 0.0
        num_batches = 0
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Validation")
            
            for batch_idx, (noisy, clean) in enumerate(progress_bar):
                # Move data to device
                noisy = noisy.to(self.device)
                clean = clean.to(self.device)
                
                # Forward pass
                denoised = self.model(noisy)
                
                # Compute loss
                loss = self.criterion(denoised, clean)
                
                # Compute SNR improvement
                snr_improvement = self._compute_batch_snr(clean, denoised)
                
                # Update metrics
                total_loss += loss.item()
                total_snr += snr_improvement
                num_batches += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.6f}',
                    'SNR': f'{snr_improvement:.2f} dB'
                })
        
        avg_loss = total_loss / num_batches
        avg_snr = total_snr / num_batches
        
        return avg_loss, avg_snr
    
    def _compute_batch_snr(self, clean: torch.Tensor, denoised: torch.Tensor) -> float:
        """Compute average SNR improvement for a batch."""
        batch_snrs = []
        
        for i in range(clean.size(0)):
            clean_signal = clean[i].cpu().numpy().flatten()
            denoised_signal = denoised[i].cpu().numpy().flatten()
            
            # Compute SNR improvement
            snr = self.signal_processor.compute_snr(clean_signal, denoised_signal)
            batch_snrs.append(snr)
        
        return np.mean(batch_snrs)
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_snrs': self.train_snrs,
            'val_snrs': self.val_snrs,
            'config': self.config
        }
        
        # Save latest checkpoint
        latest_path = os.path.join(self.model_dir, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.model_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved at epoch {epoch}")
    
    def plot_training_history(self):
        """Plot training history."""
        epochs = range(1, len(self.train_losses) + 1)
        
        # Create subplots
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
        snr_diff = [t - v for t, v in zip(self.train_snrs, self.val_snrs)]
        ax4.plot(epochs, snr_diff, 'm-', label='Train-Val SNR Difference')
        ax4.set_title('Training-Validation SNR Difference')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('SNR Difference (dB)')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.plot_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training history plot saved to {plot_path}")
    
    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.get('epochs', 100)} epochs...")
        print(f"Output directory: {self.output_dir}")
        
        start_time = datetime.now()
        
        for epoch in range(1, self.config.get('epochs', 100) + 1):
            print(f"\nEpoch {epoch}/{self.config.get('epochs', 100)}")
            print("-" * 50)
            
            # Training
            train_loss, train_snr = self.train_epoch()
            
            # Validation
            val_loss, val_snr = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_snrs.append(train_snr)
            self.val_snrs.append(val_snr)
            
            # Print epoch summary
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch} Summary:")
            print(f"  Training Loss: {train_loss:.6f}, SNR: {train_snr:.2f} dB")
            print(f"  Validation Loss: {val_loss:.6f}, SNR: {val_snr:.2f} dB")
            print(f"  Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping check
            if self.patience_counter >= self.patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break
        
        # Training completed
        training_time = datetime.now() - start_time
        print(f"\nTraining completed in {training_time}")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        
        # Plot training history
        self.plot_training_history()
        
        # Save final results
        results = {
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'best_val_loss': self.best_val_loss,
            'final_train_snr': self.train_snrs[-1],
            'final_val_snr': self.val_snrs[-1],
            'training_time': str(training_time),
            'epochs_completed': len(self.train_losses)
        }
        
        results_path = os.path.join(self.output_dir, 'training_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Training results saved to {results_path}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train ECG Denoiser')
    
    # Model parameters
    parser.add_argument('--model_type', type=str, default='full',
                       choices=['full', 'light'],
                       help='Model type (full or light)')
    parser.add_argument('--input_channels', type=int, default=1,
                       help='Number of input channels')
    parser.add_argument('--initial_filters', type=int, default=64,
                       help='Number of initial filters')
    
    # Data parameters
    parser.add_argument('--use_synthetic_data', action='store_true', default=True,
                       help='Use synthetic data for training')
    parser.add_argument('--num_signals', type=int, default=1000,
                       help='Number of synthetic signals to generate')
    parser.add_argument('--sampling_rate', type=int, default=360,
                       help='Sampling rate in Hz')
    parser.add_argument('--signal_duration', type=float, default=10.0,
                       help='Signal duration in seconds')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd'],
                       help='Optimizer type')
    parser.add_argument('--scheduler', type=str, default='step',
                       choices=['step', 'cosine'],
                       help='Learning rate scheduler')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience')
    
    # Data split parameters
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training data ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation data ratio')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Create config dictionary
    config = vars(args)
    
    # Create trainer and start training
    trainer = ECGTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
