"""
Attention-ConvLSTM — Phase 3C Stage 3
=======================================

ConvLSTM augmented with a spatial-attention mechanism that reweights
the ConvLSTM hidden states before feeding the prediction head.

Attention Mechanism
-------------------
The attention operates on the TEMPORAL dimension of the hidden-state
sequence. After the stacked ConvLSTM processes all T time steps, we
collect the FINAL hidden state of each layer at every time step into
a sequence of feature maps. A lightweight attention module then learns
to weight these temporal feature maps differently, producing a
context vector that is richer than simply taking the last hidden state.

Concretely:

1. Collect H_t for t=1..T from the LAST ConvLSTM layer.
   Shape: [B, T, C_h, H, W]

2. Compute attention scores via a 1×1 Conv2d applied to each H_t:
   score_t = Conv1x1(H_t)  → scalar per pixel → shape [B, T, 1, H, W]

3. Softmax over T gives attention weights α_t (sum to 1 over time):
   α_t = softmax(score_t, dim=1)  → [B, T, 1, H, W]

4. Weighted sum over temporal dimension:
   context = Σ_t α_t * H_t       → [B, C_h, H, W]

5. The context is concatenated with the final hidden state H_T,
   then projected back to C_h channels before the prediction head.
   This lets the model exploit both the best past state AND the
   current state, without discarding temporal context.

Why this works
--------------
The standard ConvLSTM only propagates the LAST hidden state to the
prediction head, implicitly treating all time steps equally through
the LSTM gating. The attention mechanism allows the model to explicitly
re-weight which time steps were most informative for the prediction,
producing a context-aware representation that may capture, e.g., that
3 days ago fire spread more aggressively than yesterday.

Tensor shapes summary
---------------------
Input:         [B, T, 1, H, W]
ConvLSTM out:  [B, T, C_h, H, W]   (hidden states at each step, last layer)
Attention α:   [B, T, 1, H, W]     (spatial attention over time)
Context:       [B, C_h, H, W]
Concat:        [B, 2*C_h, H, W]    (context + final H_T)
Fused:         [B, C_h, H, W]      (after fusion conv)
Logits:        [B, 1, H, W]
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import List, Optional, Tuple

from .convlstm import ConvLSTMCell


class TemporalSpatialAttention(nn.Module):
    """
    Temporal-spatial attention over a sequence of hidden-state maps.

    Given H ∈ [B, T, C_h, H, W], produces a weighted context map
    ∈ [B, C_h, H, W] and the attention weight tensor [B, T, 1, H, W].

    The attention score for each time step at each pixel is computed
    by a 1×1 convolution (shared across time steps). A softmax over
    the time axis then normalises these to proper weights.
    """

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()

        # Score network: 1×1 conv collapses C_h → 1 per pixel
        # This is shared and applied identically at each time step.
        self.score_conv = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(
        self, hidden_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        hidden_seq: [B, T, C_h, H, W]

        Returns
        -------
        context:      [B, C_h, H, W]   — attention-weighted sum of hidden states
        attn_weights: [B, T, 1, H, W]  — per-pixel attention weights (sum=1 over T)
        """
        B, T, C_h, H, W = hidden_seq.shape

        # Reshape to [B*T, C_h, H, W] to apply the shared 1×1 conv
        h_flat = hidden_seq.view(B * T, C_h, H, W)

        # Compute raw scores: [B*T, 1, H, W]
        scores_flat = self.score_conv(h_flat)

        # Reshape back: [B, T, 1, H, W]
        scores = scores_flat.view(B, T, 1, H, W)

        # Softmax over the TEMPORAL dimension (dim=1) per pixel
        # After softmax: each pixel has T attention weights summing to 1
        attn_weights = torch.softmax(scores, dim=1)  # [B, T, 1, H, W]

        # Weighted sum over time: Σ_t α_t * H_t
        # hidden_seq: [B, T, C_h, H, W]   attn_weights: [B, T, 1, H, W]
        context = (attn_weights * hidden_seq).sum(dim=1)  # [B, C_h, H, W]

        return context, attn_weights


class AttentionConvLSTMModel(nn.Module):
    """
    Attention-enhanced ConvLSTM for wildfire-spread prediction.

    Architecture
    ------------
    1. Stacked ConvLSTM layers process the input sequence step-by-step.
    2. Hidden states from the LAST ConvLSTM layer at ALL time steps
       are collected into a sequence tensor.
    3. TemporalSpatialAttention reweights these hidden states over time
       per spatial location to produce a context vector.
    4. The context is concatenated with the final hidden state, then
       fused via a 3×3 Conv2d + BN + ReLU to produce a single
       C_h-channel feature map.
    5. Optional Dropout2d for regularisation.
    6. 1×1 Conv2d prediction head → single logit per pixel.

    Input shape:  [B, T, C_in, H, W]
    Output shape: [B, 1, H, W]         (logits)

    Parameters
    ----------
    in_channels:     Input channels per time step (1 for binary fire mask).
    hidden_channels: List of hidden channel counts for each ConvLSTM layer.
    kernel_size:     Convolution kernel size (same for all layers, must be odd).
    dropout:         Spatial dropout probability (0 = disabled).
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

        # Stacked ConvLSTM cells (same as base ConvLSTM)
        cells: List[ConvLSTMCell] = []
        for i, c_h in enumerate(hidden_channels):
            c_in = in_channels if i == 0 else hidden_channels[i - 1]
            cells.append(ConvLSTMCell(c_in, c_h, kernel_size))
        self.cells = nn.ModuleList(cells)

        # Temporal-spatial attention over the LAST layer's hidden-state sequence
        last_c_h = hidden_channels[-1]
        self.attention = TemporalSpatialAttention(last_c_h)

        # Fusion: concatenate context + final hidden state → project back to C_h
        # Input: 2 * last_c_h channels; Output: last_c_h channels
        padding = kernel_size // 2
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * last_c_h, last_c_h, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(last_c_h),
            nn.ReLU(inplace=True),
        )

        # Optional spatial dropout
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else None

        # Prediction head
        self.head = nn.Conv2d(last_c_h, 1, kernel_size=1)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x: [B, T, C_in, H, W]

        Returns
        -------
        logits: [B, 1, H, W]
        """
        B, T, C, H, W = x.shape

        # Initialise hidden states for every layer
        states: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.n_layers

        # Collect last-layer hidden states at each time step
        last_layer_hidden_seq: List[torch.Tensor] = []

        for t in range(T):
            x_t = x[:, t]  # [B, C_in, H, W]

            for layer_idx, cell in enumerate(self.cells):
                x_t, c_t = cell(x_t, states[layer_idx])
                states[layer_idx] = (x_t, c_t)

                # Collect only the last layer's hidden states
                if layer_idx == self.n_layers - 1:
                    last_layer_hidden_seq.append(x_t)  # [B, C_h, H, W]

        # Stack to [B, T, C_h, H, W]
        hidden_seq = torch.stack(last_layer_hidden_seq, dim=1)  # [B, T, C_h_last, H, W]

        # Apply temporal-spatial attention
        context, _attn_weights = self.attention(hidden_seq)  # [B, C_h_last, H, W]

        # Final hidden state H_T from the last layer
        final_h = x_t  # [B, C_h_last, H, W]   (x_t from last iteration = last layer H_T)

        # Fuse context + final hidden state
        fused = torch.cat([context, final_h], dim=1)  # [B, 2*C_h, H, W]
        fused = self.fusion(fused)                     # [B, C_h, H, W]

        if self.dropout is not None:
            fused = self.dropout(fused)

        # Produce logit map
        logits = self.head(fused)  # [B, 1, H, W]
        return logits

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Like forward(), but also returns attention weights for visualisation.

        Returns
        -------
        logits:       [B, 1, H, W]
        attn_weights: [B, T, 1, H, W]
        """
        B, T, C, H, W = x.shape
        states: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.n_layers
        last_layer_hidden_seq: List[torch.Tensor] = []

        for t in range(T):
            x_t = x[:, t]
            for layer_idx, cell in enumerate(self.cells):
                x_t, c_t = cell(x_t, states[layer_idx])
                states[layer_idx] = (x_t, c_t)
                if layer_idx == self.n_layers - 1:
                    last_layer_hidden_seq.append(x_t)

        hidden_seq = torch.stack(last_layer_hidden_seq, dim=1)
        context, attn_weights = self.attention(hidden_seq)
        final_h = x_t

        fused = torch.cat([context, final_h], dim=1)
        fused = self.fusion(fused)

        if self.dropout is not None:
            fused = self.dropout(fused)

        logits = self.head(fused)
        return logits, attn_weights

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities. Shape: [B, 1, H, W]."""
        return torch.sigmoid(self(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
