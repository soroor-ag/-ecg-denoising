import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class AttentionModule(nn.Module):
    """Attention mechanism for feature selection in the bottleneck."""
    
    def __init__(self, in_channels: int):
        super(AttentionModule, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(in_channels, in_channels // 8, 1),
            nn.ReLU(),
            nn.Conv1d(in_channels // 8, in_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_weights = self.attention(x)
        return x * attention_weights


class EncoderBlock(nn.Module):
    """Encoder block with convolution, batch norm, and max pooling."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(EncoderBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        self.pool = nn.MaxPool1d(2)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        conv_out = self.conv(x)
        pooled = self.pool(conv_out)
        return pooled, conv_out


class DecoderBlock(nn.Module):
    """Decoder block with upsampling, skip connections, and convolution."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(DecoderBlock, self).__init__()
        self.upsample = nn.ConvTranspose1d(in_channels, out_channels, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv1d(out_channels * 2, out_channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = self.upsample(x)
        # Ensure skip connection has the same length
        if upsampled.size(-1) != skip.size(-1):
            upsampled = F.interpolate(upsampled, size=skip.size(-1), mode='linear')
        concatenated = torch.cat([upsampled, skip], dim=1)
        return self.conv(concatenated)


class ECGDenoiser(nn.Module):
    """
    ECG Denoiser using Encoder-Decoder architecture with attention mechanisms.
    
    This model is designed to remove various types of noise from ECG signals:
    - Baseline wander
    - Muscle artifacts
    - Electrode motion artifacts
    - Power line interference
    
    Architecture:
    - Encoder: 4 blocks with max pooling for feature extraction
    - Bottleneck: Attention mechanism for feature selection
    - Decoder: 4 blocks with skip connections for signal reconstruction
    """
    
    def __init__(self, input_channels: int = 1, initial_filters: int = 64):
        super(ECGDenoiser, self).__init__()
        
        # Encoder path
        self.encoder1 = EncoderBlock(input_channels, initial_filters)
        self.encoder2 = EncoderBlock(initial_filters, initial_filters * 2)
        self.encoder3 = EncoderBlock(initial_filters * 2, initial_filters * 4)
        self.encoder4 = EncoderBlock(initial_filters * 4, initial_filters * 8)
        
        # Bottleneck with attention
        self.bottleneck = nn.Sequential(
            nn.Conv1d(initial_filters * 8, initial_filters * 16, 3, padding=1),
            nn.BatchNorm1d(initial_filters * 16),
            nn.ReLU(),
            AttentionModule(initial_filters * 16),
            nn.Conv1d(initial_filters * 16, initial_filters * 8, 3, padding=1),
            nn.BatchNorm1d(initial_filters * 8),
            nn.ReLU()
        )
        
        # Decoder path
        self.decoder4 = DecoderBlock(initial_filters * 8, initial_filters * 4)
        self.decoder3 = DecoderBlock(initial_filters * 4, initial_filters * 2)
        self.decoder2 = DecoderBlock(initial_filters * 2, initial_filters)
        self.decoder1 = DecoderBlock(initial_filters, initial_filters // 2)
        
        # Final output layer
        self.final_conv = nn.Conv1d(initial_filters // 2, input_channels, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder-decoder network.
        
        Args:
            x: Input tensor of shape (batch_size, channels, signal_length)
            
        Returns:
            Denoised signal tensor of the same shape as input
        """
        # Encoder path with skip connections
        x1, skip1 = self.encoder1(x)
        x2, skip2 = self.encoder2(x1)
        x3, skip3 = self.encoder3(x2)
        x4, skip4 = self.encoder4(x3)
        
        # Bottleneck with attention
        bottleneck = self.bottleneck(x4)
        
        # Decoder path with skip connections
        d4 = self.decoder4(bottleneck, skip4)
        d3 = self.decoder3(d4, skip3)
        d2 = self.decoder2(d3, skip2)
        d1 = self.decoder1(d2, skip1)
        
        # Final output
        output = self.final_conv(d1)
        
        return output
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights for visualization and analysis.
        
        Args:
            x: Input tensor
            
        Returns:
            Attention weights tensor
        """
        # Forward pass through encoder
        x1, _ = self.encoder1(x)
        x2, _ = self.encoder2(x1)
        x3, _ = self.encoder3(x2)
        x4, _ = self.encoder4(x3)
        
        # Get attention weights from bottleneck
        bottleneck_conv = self.bottleneck[0:3]  # Conv + BN + ReLU
        attention_module = self.bottleneck[3]   # Attention module
        
        features = bottleneck_conv(x4)
        attention_weights = attention_module.attention(features)
        
        return attention_weights


class ECGDenoiserLight(nn.Module):
    """
    Lightweight version of ECG Denoiser for real-time applications.
    
    Reduced complexity while maintaining good denoising performance.
    Suitable for embedded systems and real-time processing.
    """
    
    def __init__(self, input_channels: int = 1, initial_filters: int = 32):
        super(ECGDenoiserLight, self).__init__()
        
        # Simplified encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, initial_filters, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(initial_filters, initial_filters * 2, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Simplified bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv1d(initial_filters * 2, initial_filters * 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(initial_filters * 4, initial_filters * 2, 3, padding=1),
            nn.ReLU()
        )
        
        # Simplified decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(initial_filters * 2, initial_filters, 2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose1d(initial_filters, input_channels, 2, stride=2),
            nn.Tanh()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the lightweight network."""
        encoded = self.encoder(x)
        bottleneck = self.bottleneck(encoded)
        decoded = self.decoder(bottleneck)
        
        # Ensure output has same length as input
        if decoded.size(-1) != x.size(-1):
            decoded = F.interpolate(decoded, size=x.size(-1), mode='linear')
        
        return decoded


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = ECGDenoiser()
    light_model = ECGDenoiserLight()
    
    # Create dummy input
    batch_size, channels, signal_length = 4, 1, 1000
    dummy_input = torch.randn(batch_size, channels, signal_length)
    
    # Test forward pass
    output = model(dummy_input)
    light_output = light_model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Light output shape: {light_output.shape}")
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Light model parameters: {count_parameters(light_model):,}")
    
    # Test attention weights
    attention_weights = model.get_attention_weights(dummy_input)
    print(f"Attention weights shape: {attention_weights.shape}")
