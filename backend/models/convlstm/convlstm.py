"""
ConvLSTM — Phase 3C Stage 3
============================

Convolutional LSTM for spatiotemporal wildfire-spread prediction.

Architecture
------------
A ConvLSTM cell replaces the standard LSTM's matrix-vector products with
2-D convolutions, allowing both spatial and temporal dependencies to be
captured jointly. For each time step t:

    i_t = σ(W_xi * X_t + W_hi * H_{t-1} + b_i)
    f_t = σ(W_xf * X_t + W_hf * H_{t-1} + b_f)
    g_t = tanh(W_xg * X_t + W_hg * H_{t-1} + b_g)
    o_t = σ(W_xo * X_t + W_ho * H_{t-1} + b_o)
    C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
    H_t = o_t ⊙ tanh(C_t)

where * denotes convolution and ⊙ is element-wise multiplication.

All W tensors are spatial convolutions with `same` padding, preserving H×W.

Tensor Flow
-----------
Input:   [B, T, C_in, H, W]
Output:  [B, 1, H, W]          (raw logits — apply sigmoid outside for probs)

Usage
-----
model = ConvLSTMModel(
    in_channels=1,
    hidden_channels=[32, 16],
    kernel_size=3,
    n_layers=2,
    dropout=0.2,
)
logits = model(x)   # x: [B, T, 1, H, W]
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List, Optional, Tuple


class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell operating at one spatial scale.

    All gates use Conv2d with same-padding to preserve spatial dimensions.

    Parameters
    ----------
    in_channels:    Number of input feature channels (C_in).
    hidden_channels:Number of hidden/output feature channels (C_h).
    kernel_size:    Convolution kernel size (square). Must be odd.
    bias:           Whether to add a learnable bias term.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2  # same-padding: output H,W == input H,W

        # A single combined convolution for all 4 gates (input, forget, gate, output).
        # Input: concatenation of [X_t, H_{t-1}] along the channel dimension.
        # Output: 4 × hidden_channels feature maps; split into gates inside forward().
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process one time step.

        Parameters
        ----------
        x_t:   [B, in_channels, H, W]  — input at time step t.
        state: ([B, C_h, H, W], [B, C_h, H, W]) — (H_{t-1}, C_{t-1}).
               If None, zero-initialised.

        Returns
        -------
        H_t:   [B, hidden_channels, H, W]
        C_t:   [B, hidden_channels, H, W]
        """
        B, _, H, W = x_t.shape

        if state is None:
            H_prev = x_t.new_zeros(B, self.hidden_channels, H, W)
            C_prev = x_t.new_zeros(B, self.hidden_channels, H, W)
        else:
            H_prev, C_prev = state

        # Concatenate input and previous hidden state along channel axis
        combined = torch.cat([x_t, H_prev], dim=1)  # [B, C_in+C_h, H, W]

        # Compute all 4 gate activations in one convolution pass
        gates = self.conv(combined)  # [B, 4*C_h, H, W]

        # Split into individual gates
        i, f, g, o = torch.chunk(gates, 4, dim=1)

        # Apply activations
        i = torch.sigmoid(i)            # input gate
        f = torch.sigmoid(f)            # forget gate
        g = torch.tanh(g)               # cell gate
        o = torch.sigmoid(o)            # output gate

        # Update cell and hidden state
        C_t = f * C_prev + i * g       # [B, C_h, H, W]
        H_t = o * torch.tanh(C_t)      # [B, C_h, H, W]

        return H_t, C_t

    def init_hidden(self, batch_size: int, height: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return zero-initialised (H_0, C_0)."""
        device = next(self.parameters()).device
        h = torch.zeros(batch_size, self.hidden_channels, height, width, device=device)
        c = torch.zeros(batch_size, self.hidden_channels, height, width, device=device)
        return h, c


class ConvLSTMModel(nn.Module):
    """
    Stacked ConvLSTM for pixel-wise binary wildfire-spread prediction.

    Architecture
    ------------
    1. Optional input projection Conv2d  (maps C_in → hidden_channels[0])
    2. N stacked ConvLSTM layers         (each preserves H, W)
    3. Optional spatial dropout          (applied to final hidden state)
    4. 1×1 Conv2d prediction head        (hidden_channels[-1] → 1 logit per pixel)

    Input shape:  [B, T, C_in, H, W]   (T = sequence length, C_in = 1 for binary masks)
    Output shape: [B, 1, H, W]         (logits — NOT probabilities)

    Use BCEWithLogitsLoss during training (numerically stable).
    Apply sigmoid only for inference probabilities.

    Parameters
    ----------
    in_channels:     Input channels per time step (1 for binary fire mask).
    hidden_channels: List of hidden channel counts for each ConvLSTM layer.
    kernel_size:     Convolution kernel size (same for all layers).
    n_layers:        Number of stacked ConvLSTM layers (overrides hidden_channels length if provided separately).
    dropout:         Spatial dropout probability on final hidden state (0 = disabled).
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: List[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 16]

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dropout_p = dropout
        self.n_layers = len(hidden_channels)

        # Build stacked ConvLSTM cells
        cells: List[ConvLSTMCell] = []
        for i, c_h in enumerate(hidden_channels):
            c_in = in_channels if i == 0 else hidden_channels[i - 1]
            cells.append(ConvLSTMCell(c_in, c_h, kernel_size))
        self.cells = nn.ModuleList(cells)

        # Spatial dropout on the final hidden state
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else None

        # Prediction head: 1×1 conv to produce single-channel logit map
        self.head = nn.Conv2d(hidden_channels[-1], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all time steps and all layers.

        Parameters
        ----------
        x: [B, T, C_in, H, W]

        Returns
        -------
        logits: [B, 1, H, W]
        """
        B, T, C, H, W = x.shape

        # Initialise hidden states for each layer
        states: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.n_layers

        # Iterate over time steps
        for t in range(T):
            x_t = x[:, t]  # [B, C, H, W]

            for layer_idx, cell in enumerate(self.cells):
                x_t, c_t = cell(x_t, states[layer_idx])
                states[layer_idx] = (x_t, c_t)
                # x_t is now H_t for this layer, becomes input to next layer

        # x_t is now the final hidden state of the last layer: [B, C_h_last, H, W]
        final_h = x_t

        if self.dropout is not None:
            final_h = self.dropout(final_h)

        # Produce logit map: [B, 1, H, W]
        logits = self.head(final_h)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities. Shape: [B, 1, H, W]."""
        return torch.sigmoid(self(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
