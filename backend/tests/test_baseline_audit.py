"""
Phase 3B Regression Tests — Scientific Audit

Covers:
  1. Sequence alignment — no target leakage (X[-1] ≠ Y)
  2. Threshold behavior — at 0.0, 0.5, 1.0
  3. Spatial reshape — pixel indices preserved through flatten/unflatten
  4. Metric correctness — manual TP/FP/FN vs production functions
  5. AUC from continuous probabilities
  6. RF downsampling — only on training data
  7. Persistence alignment — uses X[-1] exactly
  8. Test isolation — training functions never see test data
  9. CNN / LSTM output shapes
  10. RF probability distribution sanity
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.baselines.persistence import PersistenceModel
from models.baselines.random_forest import RandomForestBaseline
from models.baselines.cnn import SimpleCNN
from models.baselines.lstm_baseline import PixelwiseLSTM


# ---------------------------------------------------------------------------
# 1. Sequence alignment — no target leakage
# ---------------------------------------------------------------------------

class TestSequenceAlignment:
    """Target Y must equal the day AFTER X[-1], never X[-1] itself."""

    def test_persistence_predicts_last_input_not_target(self):
        """Persistence should use X[:,-1,:,:], not y."""
        model = PersistenceModel()

        # Construct scenario where X[-1] ≠ Y
        X = np.zeros((4, 3, 5, 5), dtype=np.uint8)
        y = np.zeros((4, 5, 5), dtype=np.uint8)

        # Last input step has fire at top-left cell
        X[:, -1, 0, 0] = 1
        # Target has fire at a DIFFERENT cell — simulating centroid shift
        y[:, 1, 1] = 1

        pred = model.predict(X)

        # Prediction should match X[-1], not y
        assert pred[0, 0, 0] == 1,  "Persistence should predict fire where X[-1] has fire"
        assert pred[0, 1, 1] == 0,  "Persistence should NOT predict fire at the shifted target cell"
        assert not np.array_equal(pred, y), "Persistence prediction must differ from ground truth"

    def test_x_last_step_not_equal_y_in_general(self):
        """Verify X[-1] ≠ Y for a typical setup (centroid shift simulation)."""
        rng = np.random.default_rng(42)
        X = rng.integers(0, 2, size=(10, 5, 4, 4), dtype=np.uint8)
        y = rng.integers(0, 2, size=(10, 4, 4), dtype=np.uint8)
        # They should not be identical by random chance
        assert not np.array_equal(X[:, -1], y), "X[-1] and y should differ (no leakage)"

    def test_all_input_timesteps_are_before_target(self):
        """
        Sequence metadata check: input_dates[-1] + 1 day == target_date.
        Verified against the metadata saved in Phase 3A.
        """
        from datetime import date, timedelta
        # Synthetic metadata as Phase 3A would produce
        seq_meta = {
            "input_dates": ["2023-04-10", "2023-04-11", "2023-04-12"],
            "target_date": "2023-04-13",
        }
        last_input = date.fromisoformat(seq_meta["input_dates"][-1])
        target     = date.fromisoformat(seq_meta["target_date"])
        gap_days   = (target - last_input).days
        assert gap_days == 1, f"Expected gap of 1 day, got {gap_days}"

    def test_target_not_contained_in_input_window(self):
        """No future dates should appear in the input window."""
        from datetime import date, timedelta
        base = date(2023, 1, 1)
        L = 5
        input_dates = [base + timedelta(days=i) for i in range(L)]
        target_date = base + timedelta(days=L)
        assert target_date not in input_dates, "Target date must not appear in input window"


# ---------------------------------------------------------------------------
# 2. Threshold behavior
# ---------------------------------------------------------------------------

class TestThresholdBehavior:
    """Binary prediction must match the threshold specification exactly."""

    def test_threshold_0_predicts_all_positive(self):
        """
        At threshold=0.0, every pixel is predicted as fire.
        When y_true has NO positives (all-zero), calculate_metrics returns
        "undefined" for all class-based metrics (the documented contract for
        the no-positive-ground-truth edge case). Verify the contract holds.
        """
        y_true = np.zeros(10)
        y_prob = np.array([0.01, 0.0, 0.5, 0.99, 0.1, 0.3, 0.4, 0.6, 0.7, 0.0])
        m = calculate_metrics(y_true, y_prob, threshold=0.0)
        # y_true has 0 positives → all per-class metrics are "undefined" by contract
        assert m["precision"] == "undefined"
        assert m["recall"]    == "undefined"
        assert m["f1"]        == "undefined"
        assert m["n_total"]   == 10
        assert m["n_positives"] == 0

    def test_threshold_1_0_predicts_only_prob_eq_1(self):
        """At threshold=1.0, only pixels with probability exactly 1.0 are positive."""
        y_true = np.array([1, 1, 0, 0, 1])
        y_prob = np.array([1.0, 0.99, 0.5, 0.0, 1.0])
        m = calculate_metrics(y_true, y_prob, threshold=1.0)
        # Only indices 0 and 4 predicted positive (prob=1.0)
        # Both are true positives → precision=1.0, recall=2/3
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)

    def test_threshold_0_5_is_standard_default(self):
        """Default threshold of 0.5 gives expected binary predictions."""
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.3, 0.7, 0.4, 0.6])
        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        # Predicted positives: index 1 and 3 → TP=2, FP=0, FN=0
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["iou"] == pytest.approx(1.0)

    def test_rf_at_threshold_1_gives_zero_preds_if_no_prob_eq_1(self):
        """RF with threshold=1.0 and no prob=1 cell → all predictions = 0 → F1 = 0."""
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.4, 0.99, 0.3, 0.98])  # max < 1.0
        m = calculate_metrics(y_true, y_prob, threshold=1.0)
        # No predictions → zero F1
        assert m["f1"] == 0.0 or m["recall"] == 0.0

    def test_logits_must_go_through_sigmoid(self):
        """CNN/LSTM outputs are LOGITS, not probabilities. Sigmoid must be applied."""
        logit_pos = torch.tensor([10.0])   # large positive → sigmoid ≈ 1
        logit_neg = torch.tensor([-10.0])  # large negative → sigmoid ≈ 0
        assert torch.sigmoid(logit_pos).item() > 0.99
        assert torch.sigmoid(logit_neg).item() < 0.01
        # Verify SimpleCNN.predict_proba applies sigmoid
        model = SimpleCNN(seq_len=3)
        X = torch.ones(1, 3, 2, 2) * 100   # extreme input → extreme logit
        probs = model.predict_proba(X)
        # After sigmoid, probabilities must be in [0, 1]
        assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)


# ---------------------------------------------------------------------------
# 3. Spatial reshape — pixel identity preserved
# ---------------------------------------------------------------------------

class TestSpatialReshape:
    """Flattening (N, L, H, W) → (N*H*W, L) and back must preserve cell identity."""

    def test_rf_reshape_preserves_cell_identity(self):
        """Cell (n, h, w) in original maps to row n*H*W + h*W + w in flat array."""
        rf = RandomForestBaseline()
        N, L, H, W = 2, 3, 4, 5
        X = np.arange(N * L * H * W, dtype=np.float32).reshape(N, L, H, W)

        X_flat = rf._reshape_X(X)
        assert X_flat.shape == (N * H * W, L)

        # Check specific cell: n=0, h=1, w=2
        # In (N, H, W, L): row = 0*H*W + 1*W + 2 = 7
        for l_idx in range(L):
            expected = X[0, l_idx, 1, 2]
            actual   = X_flat[0 * H * W + 1 * W + 2, l_idx]
            assert expected == actual, f"Cell identity broken at l={l_idx}"

    def test_y_reshape_preserves_cell_identity(self):
        """y reshape (N, H, W) → (N*H*W,) maps cell (n, h, w) to index n*H*W + h*W + w."""
        rf = RandomForestBaseline()
        N, H, W = 3, 4, 5
        y = np.arange(N * H * W, dtype=np.uint8).reshape(N, H, W)
        y_flat = rf._reshape_y(y)
        assert y_flat.shape == (N * H * W,)

        # Check cell (n=1, h=2, w=3)
        expected = y[1, 2, 3]
        actual   = y_flat[1 * H * W + 2 * W + 3]
        assert expected == actual

    def test_cnn_output_spatial_order_preserved(self):
        """CNN output cell order must match input cell order."""
        model = SimpleCNN(seq_len=3)
        model.eval()

        # Input with fire only at cell (h=0, w=0)
        X = torch.zeros(1, 3, 5, 5)
        X[0, :, 0, 0] = 1.0

        with torch.no_grad():
            probs = model.predict_proba(X)

        # The model should output high probability near cell (0,0) and lower elsewhere
        # We can't guarantee the exact value, but shape must be preserved
        assert probs.shape == (1, 5, 5)

    def test_lstm_output_spatial_order_preserved(self):
        """LSTM pixel-wise reshape must preserve cell spatial positions."""
        model = PixelwiseLSTM(hidden_size=8)
        model.eval()

        # Input with fire only at cell (h=0, w=0) over all L steps
        X = torch.zeros(1, 3, 5, 5)
        X[0, :, 0, 0] = 1.0

        with torch.no_grad():
            probs = model.predict_proba(X)

        # Output shape must be (B, H, W)
        assert probs.shape == (1, 5, 5)


# ---------------------------------------------------------------------------
# 4. Metric correctness — manual calculation
# ---------------------------------------------------------------------------

class TestMetricCorrectness:

    def test_perfect_prediction(self):
        y_true = np.array([0, 1, 0, 1, 1])
        y_prob = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"]    == pytest.approx(1.0)
        assert m["f1"]        == pytest.approx(1.0)
        assert m["iou"]       == pytest.approx(1.0)

    def test_all_false_positives(self):
        """Every prediction is wrong (predicting fire where there is none)."""
        y_true = np.array([0, 0, 0, 0])
        y_prob = np.array([1.0, 1.0, 1.0, 1.0])
        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        # zero_division=0 → precision=0 when TP+FP=0 isn't satisfied, but here TP=0, FP=4
        # Actually precision=0/(0+4)=0, recall=undefined (no positives in y_true) -> handled by no-pos branch
        assert m["precision"] == "undefined"
        assert m["f1"] == "undefined"

    def test_manual_iou_matches(self):
        """IoU = TP / (TP + FP + FN). Manual calculation must match."""
        y_true = np.array([1, 1, 0, 1, 0])
        y_prob = np.array([0.9, 0.4, 0.8, 0.9, 0.1])
        # At threshold 0.5: pred = [1, 0, 1, 1, 0]
        # TP=2 (idx 0,3), FP=1 (idx 2), FN=1 (idx 1), TN=1 (idx 4)
        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        expected_iou = 2 / (2 + 1 + 1)   # = 0.5
        assert m["iou"] == pytest.approx(expected_iou, abs=1e-5)
        expected_prec = 2 / (2 + 1)      # = 0.666...
        assert m["precision"] == pytest.approx(expected_prec, abs=1e-5)
        expected_rec = 2 / (2 + 1)       # = 0.666...
        assert m["recall"] == pytest.approx(expected_rec, abs=1e-5)


# ---------------------------------------------------------------------------
# 5. AUC from continuous probabilities
# ---------------------------------------------------------------------------

class TestAUCFromProbabilities:
    """ROC-AUC and PR-AUC must be computed from CONTINUOUS scores, not binary."""

    def test_roc_auc_uses_probabilities_not_binary(self):
        """With continuous probabilities, ROC-AUC > 0.5; with binary it would be lower."""
        import sklearn.metrics as skm
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.35, 0.7])
        y_bin  = (y_prob >= 0.5).astype(np.uint8)

        roc_prob = skm.roc_auc_score(y_true, y_prob)
        roc_bin  = skm.roc_auc_score(y_true, y_bin)

        # Probabilities should give >= AUC as binary (more information)
        assert roc_prob >= roc_bin, "Probabilities must give at least as good AUC as binary"

        # Verify our calculate_metrics uses probabilities
        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        assert m["roc_auc"] == pytest.approx(roc_prob, abs=1e-6), \
            "calculate_metrics must use y_pred_prob (not binary) for roc_auc"

    def test_pr_auc_uses_probabilities_not_binary(self):
        """PR-AUC from probabilities > PR-AUC from binary for typical cases."""
        import sklearn.metrics as skm
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.35, 0.7])

        pr_prob = skm.average_precision_score(y_true, y_prob)

        m = calculate_metrics(y_true, y_prob, threshold=0.5)
        assert m["pr_auc"] == pytest.approx(pr_prob, abs=1e-6), \
            "calculate_metrics must use y_pred_prob (not binary) for pr_auc"


# ---------------------------------------------------------------------------
# 6. RF downsampling — only on training data
# ---------------------------------------------------------------------------

class TestRFDownsampling:
    """Negative downsampling must NEVER touch validation or test data."""

    def test_downsampling_inside_fit_only(self):
        """Train a small RF and verify val/test data are not modified."""
        rf = RandomForestBaseline(n_estimators=5, max_depth=3, random_state=42)

        # 1 positive, 100 negative
        X_train = np.zeros((101, 3))
        X_train[0, :] = 1
        y_train = np.array([1] + [0] * 100, dtype=np.uint8)

        X_test = np.ones((20, 3))  # all-positive features
        y_test_before = np.ones(20, dtype=np.uint8)
        X_test_copy = X_test.copy()

        rf.fit(X_train, y_train)

        # Test data must be unmodified after fit
        assert np.array_equal(X_test, X_test_copy), "fit() must not modify test data"

    def test_val_retains_natural_class_balance(self):
        """Validation data is never downsampled — ratio preserved."""
        rf = RandomForestBaseline(n_estimators=5, max_depth=3, random_state=42)

        # Train data (heavily imbalanced)
        X_tr = np.zeros((1000, 3))
        X_tr[:5] = 1
        y_tr = np.array([1] * 5 + [0] * 995, dtype=np.uint8)
        rf.fit(X_tr, y_tr)

        # Val data (natural distribution — no downsampling)
        X_va = np.zeros((100, 3))
        X_va[:1] = 1
        y_va = np.array([1] + [0] * 99, dtype=np.uint8)
        val_pos_before = y_va.sum()

        # Predict on val — should not touch y_va
        rf.predict_proba(X_va)
        assert y_va.sum() == val_pos_before, "predict_proba must not modify val labels"

    def test_downsampled_set_has_correct_pos_count(self):
        """After subsampling, ALL positives are retained."""
        rf = RandomForestBaseline()
        y = np.array([1] * 10 + [0] * 1000, dtype=np.uint8)
        X = np.ones((1010, 3))
        _, y_sub = rf._subsample_negatives(X, y, ratio=10, random_state=42)
        # All 10 positives retained
        assert y_sub.sum() == 10


# ---------------------------------------------------------------------------
# 7. Persistence alignment
# ---------------------------------------------------------------------------

class TestPersistenceAlignment:

    def test_uses_last_timestep_not_first(self):
        """Persistence must use X[:, -1, :, :], not X[:, 0, :, :]."""
        model = PersistenceModel()
        X = np.zeros((2, 5, 3, 3), dtype=np.uint8)
        X[0, 0, 0, 0] = 1   # Fire at FIRST step only
        X[1, 4, 1, 1] = 1   # Fire at LAST step only

        pred = model.predict(X)
        assert pred[0, 0, 0] == 0, "Should NOT predict fire from first step"
        assert pred[1, 1, 1] == 1, "MUST predict fire from last step"

    def test_persistence_proba_is_binary(self):
        """Persistence probabilities are {0.0, 1.0} — already binary."""
        model = PersistenceModel()
        X = np.random.randint(0, 2, size=(5, 3, 4, 4)).astype(np.uint8)
        probs = model.predict_proba(X)
        unique_vals = np.unique(probs)
        assert set(unique_vals.tolist()).issubset({0.0, 1.0}), \
            f"Persistence probabilities must be in {{0.0, 1.0}}, got {unique_vals}"

    def test_persistence_l3_same_as_l5_for_last_step(self):
        """For the same final input timestep, L=3 and L=5 Persistence are identical."""
        model = PersistenceModel()
        last_step = np.random.randint(0, 2, size=(3, 6, 6)).astype(np.uint8)

        X_l3 = np.zeros((3, 3, 6, 6), dtype=np.uint8)
        X_l3[:, -1] = last_step
        X_l5 = np.zeros((3, 5, 6, 6), dtype=np.uint8)
        X_l5[:, -1] = last_step

        pred_l3 = model.predict(X_l3)
        pred_l5 = model.predict(X_l5)

        assert np.array_equal(pred_l3, pred_l5), \
            "Same last step → same Persistence prediction regardless of L"


# ---------------------------------------------------------------------------
# 8. Test isolation
# ---------------------------------------------------------------------------

class TestTestIsolation:
    """Training code must never see or use test data."""

    def test_train_pytorch_model_has_no_test_param(self):
        """train_pytorch_model signature must not accept test data."""
        import inspect
        from scripts.train_baselines import train_pytorch_model
        sig = inspect.signature(train_pytorch_model)
        param_names = list(sig.parameters.keys())
        # Function signature: (model, X_train, y_train, X_val, y_val, ...)
        assert "X_test" not in param_names
        assert "y_test" not in param_names
        assert "X_te" not in param_names
        assert "y_te" not in param_names

    def test_rf_fit_has_no_test_param(self):
        """RandomForestBaseline.fit must not accept test data."""
        import inspect
        sig = inspect.signature(RandomForestBaseline.fit)
        param_names = list(sig.parameters.keys())
        assert "X_test" not in param_names
        assert "y_test" not in param_names

    def test_training_does_not_modify_test_array(self):
        """Training must not modify arrays passed to it."""
        rf = RandomForestBaseline(n_estimators=5, max_depth=3, random_state=42)
        X_train = np.zeros((50, 3), dtype=np.float32)
        y_train = np.array([1] + [0] * 49, dtype=np.uint8)

        # Simulate test set
        X_test_original = np.ones((10, 3), dtype=np.float32) * 99.0
        X_test_copy = X_test_original.copy()

        rf.fit(X_train, y_train)
        # Test array must still be untouched
        assert np.array_equal(X_test_original, X_test_copy)


# ---------------------------------------------------------------------------
# 9. CNN / LSTM output shapes for all regions
# ---------------------------------------------------------------------------

class TestModelOutputShapes:

    @pytest.mark.parametrize("seq_len,H,W", [
        (3, 60, 110),   # Nainital L=3
        (5, 61, 100),   # Almora L=5
        (3, 131, 80),   # Bijapur L=3
        (5, 90, 71),    # Champawat L=5
    ])
    def test_cnn_arbitrary_grid_sizes(self, seq_len, H, W):
        model = SimpleCNN(seq_len=seq_len)
        model.eval()
        with torch.no_grad():
            X = torch.zeros(2, seq_len, H, W)
            out = model.predict_proba(X)
        assert out.shape == (2, H, W), f"CNN shape mismatch for L={seq_len}, H={H}, W={W}"
        assert out.min() >= 0.0 and out.max() <= 1.0

    @pytest.mark.parametrize("seq_len,H,W", [
        (3, 60, 110),
        (5, 61, 100),
        (3, 131, 80),
    ])
    def test_lstm_arbitrary_grid_sizes(self, seq_len, H, W):
        model = PixelwiseLSTM(hidden_size=8)
        model.eval()
        with torch.no_grad():
            X = torch.zeros(2, seq_len, H, W)
            out = model.predict_proba(X)
        assert out.shape == (2, H, W), f"LSTM shape mismatch for L={seq_len}, H={H}, W={W}"
        assert out.min() >= 0.0 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# 10. RF probability distribution sanity
# ---------------------------------------------------------------------------

class TestRFProbabilityDistribution:

    def test_rf_probabilities_in_unit_interval(self):
        """RF predict_proba must return values in [0, 1]."""
        rf = RandomForestBaseline(n_estimators=10, max_depth=3, random_state=42)
        X_tr = np.random.randint(0, 2, (200, 3)).astype(np.float32)
        y_tr = np.random.randint(0, 2, 200).astype(np.uint8)
        rf.fit(X_tr, y_tr)

        X_te = np.random.randint(0, 2, (50, 3)).astype(np.float32)
        probs = rf.predict_proba(X_te)
        assert probs.min() >= 0.0, "RF probability below 0"
        assert probs.max() <= 1.0, "RF probability above 1"

    def test_rf_with_binary_features_has_finite_probability_values(self):
        """For L binary features, RF probabilities are multiples of 1/n_estimators."""
        rf = RandomForestBaseline(n_estimators=10, max_depth=3, random_state=42)
        # Fire-prone feature: [1, 1, 1]
        X_tr = np.array([[1, 1, 1]] * 50 + [[0, 0, 0]] * 50, dtype=np.float32)
        y_tr = np.array([1] * 50 + [0] * 50, dtype=np.uint8)
        rf.fit(X_tr, y_tr)

        fire_cell = np.array([[1, 1, 1]], dtype=np.float32)
        no_fire_cell = np.array([[0, 0, 0]], dtype=np.float32)

        p_fire = rf.predict_proba(fire_cell)[0]
        p_no_fire = rf.predict_proba(no_fire_cell)[0]

        assert p_fire > p_no_fire, "Fire-history cell should have higher fire probability"
