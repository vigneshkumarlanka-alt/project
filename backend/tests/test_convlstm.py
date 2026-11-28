"""
Phase 3C Stage 3 — ConvLSTM & Attention-ConvLSTM Test Suite
=============================================================

Covers:
1.  Dataset loader — L3 tensor shapes
2.  Dataset loader — L5 tensor shapes
3.  Dataset loader — dtype correctness
4.  Dataset loader — channel dimension present
5.  Dataset loader — value range [0, 1]
6.  pos_weight computation — capping behaviour
7.  ConvLSTMCell — forward pass shape
8.  ConvLSTMCell — state initialisation
9.  ConvLSTMCell — hidden state propagation changes over steps
10. ConvLSTMModel — L3 forward pass shape
11. ConvLSTMModel — L5 forward pass shape
12. ConvLSTMModel — output range finite (no NaN/Inf)
13. ConvLSTMModel — backward pass works (non-zero gradients)
14. ConvLSTMModel — loss computable
15. ConvLSTMModel — parameter count > 0
16. ConvLSTMModel — deterministic under same seed
17. ConvLSTMModel — predict_proba in [0, 1]
18. AttentionConvLSTMModel — L3 forward pass shape
19. AttentionConvLSTMModel — L5 forward pass shape
20. AttentionConvLSTMModel — output finite
21. AttentionConvLSTMModel — attention weights sum to 1 over T per pixel
22. AttentionConvLSTMModel — backward pass works
23. AttentionConvLSTMModel — parameter count > ConvLSTM (attention adds params)
24. AttentionConvLSTMModel — forward_with_attention shape
25. Checkpoint save and reload — model output reproduced exactly
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

# Allow running from backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.convlstm.convlstm import ConvLSTMCell, ConvLSTMModel
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.convlstm.dataset import AustraliaFireDataset, compute_pos_weight

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent.parent / "data" / "datasets" / "international" / "v1"


def _synthetic_batch(B=2, T=3, H=8, W=8) -> torch.Tensor:
    """Return a tiny synthetic batch [B, T, 1, H, W] with binary values."""
    x = torch.randint(0, 2, (B, T, 1, H, W), dtype=torch.float32)
    return x


def _synthetic_target(B=2, H=8, W=8) -> torch.Tensor:
    """Return a synthetic target [B, 1, H, W]."""
    return torch.randint(0, 2, (B, 1, H, W), dtype=torch.float32)


# ---------------------------------------------------------------------------
# 1–6: Dataset loader
# ---------------------------------------------------------------------------


class TestAustraliaFireDataset:
    """Tests that do NOT require training data on disk (use synthetic data where possible)."""

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L3.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_train_L3_shapes(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L3.npz")
        X, y = ds[0]
        # X: [T, 1, H, W]   y: [1, H, W]
        assert X.ndim == 4, f"Expected 4D X, got {X.ndim}D"
        assert y.ndim == 3, f"Expected 3D y, got {y.ndim}D"
        T, C, H, W = X.shape
        assert T == 3
        assert C == 1
        assert H == 128
        assert W == 128
        assert y.shape == (1, 128, 128)

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L5.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_train_L5_shapes(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L5.npz")
        X, y = ds[0]
        T, C, H, W = X.shape
        assert T == 5
        assert C == 1
        assert H == W == 128
        assert y.shape == (1, 128, 128)

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L3.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_dtype_is_float32(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L3.npz")
        X, y = ds[0]
        assert X.dtype == torch.float32
        assert y.dtype == torch.float32

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L3.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_channel_dimension_added(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L3.npz")
        X, y = ds[0]
        # Channel dim is explicitly index 1 for X
        assert X.shape[1] == 1, "Channel dimension must be 1 (binary fire mask)"
        # Channel dim is index 0 for y
        assert y.shape[0] == 1

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L3.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_value_range_binary(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L3.npz")
        X, y = ds[0]
        assert X.min() >= 0.0 and X.max() <= 1.0
        assert y.min() >= 0.0 and y.max() <= 1.0
        assert torch.all((X == 0.0) | (X == 1.0)), "X must be binary"
        assert torch.all((y == 0.0) | (y == 1.0)), "y must be binary"

    @pytest.mark.skipif(
        not (DATA_DIR / "train_L3.npz").exists(),
        reason="Australia NPZ data not found on disk",
    )
    def test_pos_weight_capped(self):
        ds = AustraliaFireDataset(DATA_DIR / "train_L3.npz")
        # Raw ratio is ~19,334; capped at 200
        pw = compute_pos_weight(ds, cap=200.0)
        assert pw.item() <= 200.0
        assert pw.item() > 0.0


# ---------------------------------------------------------------------------
# 7–9: ConvLSTMCell
# ---------------------------------------------------------------------------


class TestConvLSTMCell:
    def test_forward_shape(self):
        cell = ConvLSTMCell(in_channels=1, hidden_channels=8, kernel_size=3)
        x_t = torch.zeros(2, 1, 8, 8)
        H_t, C_t = cell(x_t)
        assert H_t.shape == (2, 8, 8, 8)
        assert C_t.shape == (2, 8, 8, 8)

    def test_state_initialisation_zeros(self):
        cell = ConvLSTMCell(in_channels=1, hidden_channels=4, kernel_size=3)
        x_t = torch.ones(1, 1, 4, 4)
        H_t, C_t = cell(x_t, state=None)
        # Should not error; state was None → zeros used internally
        assert H_t.shape == (1, 4, 4, 4)

    def test_hidden_state_changes_between_steps(self):
        """Verify that H changes when different inputs are fed."""
        cell = ConvLSTMCell(in_channels=1, hidden_channels=4, kernel_size=3)
        x1 = torch.zeros(1, 1, 4, 4)
        x2 = torch.ones(1, 1, 4, 4)
        H1, C1 = cell(x1)
        H2, C2 = cell(x2, state=(H1, C1))
        # H must change when input changes
        assert not torch.allclose(H1, H2), "Hidden state must update with new input"


# ---------------------------------------------------------------------------
# 10–17: ConvLSTMModel
# ---------------------------------------------------------------------------


class TestConvLSTMModel:
    # --- Helpers ---
    _L3_batch = staticmethod(lambda: _synthetic_batch(B=2, T=3, H=8, W=8))
    _L5_batch = staticmethod(lambda: _synthetic_batch(B=2, T=5, H=8, W=8))
    _target = staticmethod(lambda: _synthetic_target(B=2, H=8, W=8))

    def _small_model(self):
        return ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)

    def test_L3_forward_shape(self):
        model = self._small_model()
        logits = model(self._L3_batch())
        assert logits.shape == (2, 1, 8, 8), f"Expected (2,1,8,8) got {logits.shape}"

    def test_L5_forward_shape(self):
        model = self._small_model()
        logits = model(self._L5_batch())
        assert logits.shape == (2, 1, 8, 8)

    def test_output_finite(self):
        model = self._small_model()
        logits = model(self._L3_batch())
        assert torch.all(torch.isfinite(logits)), "Logits contain NaN/Inf!"

    def test_backward_pass(self):
        model = self._small_model()
        x = self._L3_batch()
        y = self._target()
        logits = model(x)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()
        # At least one parameter must have a non-zero gradient
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        assert has_grad, "Backward pass produced zero gradients on all parameters"

    def test_loss_computable(self):
        model = self._small_model()
        x = self._L3_batch()
        y = self._target()
        logits = model(x)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        assert loss.item() > 0.0
        assert torch.isfinite(loss)

    def test_parameter_count_positive(self):
        model = self._small_model()
        assert model.count_parameters() > 0

    def test_deterministic_under_same_seed(self):
        x = self._L3_batch()

        torch.manual_seed(99)
        m1 = ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        o1 = m1(x)

        torch.manual_seed(99)
        m2 = ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        o2 = m2(x)

        assert torch.allclose(o1, o2), "Same seed must produce identical output"

    def test_predict_proba_in_range(self):
        model = self._small_model()
        x = self._L3_batch()
        probs = model.predict_proba(x)
        assert probs.min() >= 0.0 and probs.max() <= 1.0
        assert probs.shape == (2, 1, 8, 8)


# ---------------------------------------------------------------------------
# 18–24: AttentionConvLSTMModel
# ---------------------------------------------------------------------------


class TestAttentionConvLSTMModel:
    _L3_batch = staticmethod(lambda: _synthetic_batch(B=2, T=3, H=8, W=8))
    _L5_batch = staticmethod(lambda: _synthetic_batch(B=2, T=5, H=8, W=8))
    _target = staticmethod(lambda: _synthetic_target(B=2, H=8, W=8))

    def _small_model(self):
        return AttentionConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)

    def test_L3_forward_shape(self):
        model = self._small_model()
        logits = model(self._L3_batch())
        assert logits.shape == (2, 1, 8, 8)

    def test_L5_forward_shape(self):
        model = self._small_model()
        logits = model(self._L5_batch())
        assert logits.shape == (2, 1, 8, 8)

    def test_output_finite(self):
        model = self._small_model()
        logits = model(self._L3_batch())
        assert torch.all(torch.isfinite(logits))

    def test_attention_weights_sum_to_one(self):
        """Attention weights must sum to 1 over the time axis at each pixel."""
        model = self._small_model()
        x = self._L3_batch()
        _, attn = model.forward_with_attention(x)
        # attn: [B, T, 1, H, W]
        attn_sum = attn.sum(dim=1)  # [B, 1, H, W]
        assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5), \
            "Attention weights do not sum to 1 over time axis"

    def test_backward_pass(self):
        model = self._small_model()
        x = self._L3_batch()
        y = self._target()
        logits = model(x)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        assert has_grad, "Backward pass produced zero gradients"

    def test_param_count_greater_than_base_convlstm(self):
        """Attention model has more parameters than the base ConvLSTM."""
        base = ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        attn = AttentionConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        assert attn.count_parameters() > base.count_parameters(), \
            "Attention-ConvLSTM should have more parameters than base ConvLSTM"

    def test_forward_with_attention_shapes(self):
        model = self._small_model()
        x = _synthetic_batch(B=2, T=3, H=8, W=8)
        logits, attn = model.forward_with_attention(x)
        assert logits.shape == (2, 1, 8, 8)
        assert attn.shape == (2, 3, 1, 8, 8), \
            f"Expected attn shape (2,3,1,8,8), got {attn.shape}"


# ---------------------------------------------------------------------------
# 25: Checkpoint save and reload
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_checkpoint_reload_reproduces_output(self, tmp_path):
        """Reload best checkpoint and verify output is identical."""
        model = ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        model.eval()
        x = _synthetic_batch(B=1, T=3, H=8, W=8)

        with torch.no_grad():
            out_before = model(x).clone()

        ckpt_path = tmp_path / "model_best.pt"
        torch.save(model.state_dict(), ckpt_path)

        # Create a new model instance (different random init)
        model2 = ConvLSTMModel(in_channels=1, hidden_channels=[8, 4], kernel_size=3)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model2.load_state_dict(state)
        model2.eval()

        with torch.no_grad():
            out_after = model2(x)

        assert torch.allclose(out_before, out_after, atol=1e-6), \
            "Checkpoint reload did not reproduce identical output"
