"""
FireSight AI — Phase 3C Stage 3 Models Package
================================================

ConvLSTM and Attention-ConvLSTM spatiotemporal wildfire-spread models
for Australia Black Summer pretraining.
"""
from .convlstm import ConvLSTMCell, ConvLSTMModel
from .attention_convlstm import AttentionConvLSTMModel

__all__ = ["ConvLSTMCell", "ConvLSTMModel", "AttentionConvLSTMModel"]
