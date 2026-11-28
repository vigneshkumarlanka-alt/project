"""
Tests for Phase 3B Baselines.

Coverage:
- Metric calculation (including edge cases with all 0s)
- DataLoader operations
- Persistence forward pass
- Model input/output shapes (RF, CNN, LSTM)
- Deterministic behavior
"""
import numpy as np
import pytest
import torch

from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.baselines.persistence import PersistenceModel
from models.baselines.cnn import SimpleCNN
from models.baselines.lstm_baseline import PixelwiseLSTM
from models.baselines.random_forest import RandomForestBaseline

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_calculate_metrics_normal(self):
        y_true = np.array([0, 1, 0, 1, 0])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
        
        metrics = calculate_metrics(y_true, y_prob, threshold=0.5)
        
        assert metrics["n_positives"] == 2
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["iou"] == 1.0
        assert metrics["roc_auc"] == 1.0
        assert metrics["pr_auc"] == 1.0
        
    def test_calculate_metrics_imbalanced(self):
        y_true = np.array([0, 0, 0, 0, 1])
        y_prob = np.array([0.1, 0.1, 0.8, 0.1, 0.9]) # False positive at idx 2
        
        metrics = calculate_metrics(y_true, y_prob, threshold=0.5)
        
        assert metrics["precision"] == 0.5  # 1 TP, 1 FP
        assert metrics["recall"] == 1.0     # 1 TP, 0 FN
        assert metrics["f1"] == pytest.approx(0.666, abs=1e-2)
        assert metrics["iou"] == 0.5
        
    def test_calculate_metrics_all_zeros_ground_truth(self):
        # When ground truth has no positive examples, many metrics are undefined
        y_true = np.array([0, 0, 0, 0, 0])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
        
        metrics = calculate_metrics(y_true, y_prob)
        
        assert metrics["n_positives"] == 0
        assert metrics["precision"] == "undefined"
        assert metrics["f1"] == "undefined"
        assert metrics["roc_auc"] == "undefined"
        assert metrics["pr_auc"] == "undefined"
        
    def test_find_optimal_threshold(self):
        y_true = np.array([0, 1, 0, 1])
        # A threshold of 0.7 maximizes F1
        y_prob = np.array([0.1, 0.8, 0.6, 0.9]) 
        
        thresh = find_optimal_threshold(y_true, y_prob)
        assert 0.6 < thresh <= 0.8
        
        
# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_predict_equals_last_input(self):
        model = PersistenceModel()
        
        # Shape: (N=2, L=3, H=2, W=2)
        X = np.zeros((2, 3, 2, 2), dtype=np.uint8)
        X[0, 2, 0, 0] = 1 # Last step, cell 0,0 is active
        X[1, 2, 1, 1] = 1 # Last step, cell 1,1 is active
        
        # It shouldn't care about earlier steps
        X[0, 0, 1, 1] = 1 
        
        pred = model.predict(X)
        
        assert pred.shape == (2, 2, 2)
        assert pred[0, 0, 0] == 1
        assert pred[0, 1, 1] == 0
        assert pred[1, 1, 1] == 1
        
    def test_empty_input(self):
        model = PersistenceModel()
        X = np.zeros((0, 3, 2, 2))
        assert len(model.predict(X)) == 0


class TestRandomForest:
    def test_reshaping(self):
        model = RandomForestBaseline()
        
        # (N=2, L=3, H=2, W=2)
        X = np.ones((2, 3, 2, 2))
        y = np.ones((2, 2, 2))
        
        X_flat = model._reshape_X(X)
        y_flat = model._reshape_y(y)
        
        assert X_flat.shape == (2 * 2 * 2, 3) # (8, 3)
        assert y_flat.shape == (8,)
        
    def test_subsample_negatives(self):
        model = RandomForestBaseline()
        
        # 1 pos, 100 neg
        y_flat = np.array([1] + [0] * 100)
        X_flat = np.zeros((101, 3))
        
        X_sub, y_sub = model._subsample_negatives(X_flat, y_flat, ratio=10, random_state=42)
        
        # Should keep 1 pos, and 10 neg
        assert len(y_sub) == 11
        assert y_sub.sum() == 1


class TestPyTorchModels:
    def test_cnn_shapes(self):
        model = SimpleCNN(seq_len=3)
        
        # (B=2, L=3, H=5, W=5)
        X = torch.zeros((2, 3, 5, 5))
        
        logits = model(X)
        probs = model.predict_proba(X)
        
        assert logits.shape == (2, 5, 5)
        assert probs.shape == (2, 5, 5)
        assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
        
    def test_lstm_shapes(self):
        model = PixelwiseLSTM(hidden_size=8)
        
        # (B=2, L=3, H=5, W=5)
        X = torch.zeros((2, 3, 5, 5))
        
        logits = model(X)
        probs = model.predict_proba(X)
        
        assert logits.shape == (2, 5, 5)
        assert probs.shape == (2, 5, 5)
        assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
        
    def test_deterministic_behavior(self):
        X = torch.randn((1, 3, 5, 5))
        
        torch.manual_seed(42)
        cnn1 = SimpleCNN()
        out1 = cnn1(X)
        
        torch.manual_seed(42)
        cnn2 = SimpleCNN()
        out2 = cnn2(X)
        
        assert torch.allclose(out1, out2)
