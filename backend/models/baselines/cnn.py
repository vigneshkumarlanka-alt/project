"""
Simple CNN Baseline.

A purely spatial model. Uses L timesteps as input channels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Small Fully Convolutional Network for wildfire prediction.
    
    Treats the sequence length L as the number of input channels.
    Does not use recurrent connections; just looks at local spatial
    neighborhoods across the temporal stack.
    """
    
    def __init__(self, seq_len: int = 3):
        super().__init__()
        
        self.seq_len = seq_len
        
        # Using padding=1 to keep spatial dimensions identical
        self.conv1 = nn.Conv2d(in_channels=seq_len, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=8, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(8)
        
        # 1x1 convolution for final prediction (per-pixel binary classification)
        self.conv3 = nn.Conv2d(in_channels=8, out_channels=1, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Tensor of shape (B, L, H, W) containing binary fire mask
            
        Returns:
            out: Tensor of shape (B, H, W) containing logits
        """
        # (B, L, H, W) -> (B, 16, H, W)
        x = F.relu(self.bn1(self.conv1(x)))
        
        # (B, 16, H, W) -> (B, 8, H, W)
        x = F.relu(self.bn2(self.conv2(x)))
        
        # (B, 8, H, W) -> (B, 1, H, W)
        x = self.conv3(x)
        
        # Squeeze the channel dimension since it's 1
        # (B, 1, H, W) -> (B, H, W)
        return x.squeeze(1)
        
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns probabilities [0,1] rather than logits."""
        logits = self(x)
        return torch.sigmoid(logits)
