"""
Simple LSTM Baseline.

A purely temporal model. Runs independently on each spatial grid cell.
"""
import torch
import torch.nn as nn


class PixelwiseLSTM(nn.Module):
    """
    Small LSTM that operates on each pixel independently.
    
    Treats the data as (B*H*W) independent sequences of length L.
    """
    
    def __init__(self, hidden_size: int = 8, num_layers: int = 1):
        super().__init__()
        
        # Input is just the binary fire indicator (size=1)
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Tensor of shape (B, L, H, W) containing binary fire mask
            
        Returns:
            out: Tensor of shape (B, H, W) containing logits
        """
        B, L, H, W = x.shape
        
        # Reshape to treat each pixel as an independent sequence
        # (B, L, H, W) -> (B, H, W, L) -> (B*H*W, L, 1)
        x_flat = x.permute(0, 2, 3, 1).contiguous().view(B * H * W, L, 1)
        
        # Run LSTM
        # out is (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x_flat)
        
        # Take the output of the last time step
        # (B*H*W, hidden_size)
        last_out = lstm_out[:, -1, :]
        
        # Linear layer -> logits
        # (B*H*W, 1)
        logits_flat = self.fc(last_out)
        
        # Reshape back to spatial dimensions
        # (B*H*W, 1) -> (B, H, W)
        logits = logits_flat.view(B, H, W)
        
        return logits
        
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns probabilities [0,1] rather than logits."""
        logits = self(x)
        return torch.sigmoid(logits)
