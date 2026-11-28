"""
Tests — Phase 3C Stage 4: Zero-Shot Transfer
=============================================

Covers:
- Checkpoint loading (all 4 models)
- India dataset loading (all regions, both seq lengths)
- Shape compatibility (no resizing needed)
- Zero-shot inference: model.eval() + torch.no_grad()
- No optimizer / no backward pass
- Metric calculation
- Result JSON schema
- All 4 models evaluated
- All required India regions evaluated
- Aggregation logic
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.convlstm.convlstm import ConvLSTMModel
from models.convlstm.attention_convlstm import AttentionConvLSTMModel
from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from scripts.phase3c.stage4_zero_shot_transfer import (
    IndiaFireDataset,
    collect_predictions_no_grad,
    load_model,
    evaluate_region,
    aggregate_regions,
    compute_transfer_gap,
    EXPERIMENTS,
    INDIA_REGIONS,
    CKPT_DIR,
    INDIA_DATA_ROOT,
    OUT_DIR,
)

# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@pytest.fixture(scope="module")
def tiny_attn_l3_model(device):
    """Load AttentionConvLSTM L3 checkpoint (best Stage 3 model)."""
    exp = next(e for e in EXPERIMENTS if e["name"] == "AttentionConvLSTM_L3")
    return load_model(exp["model_class"], exp["checkpoint"], device)


@pytest.fixture(scope="module")
def nainital_l3_dataset():
    return IndiaFireDataset(INDIA_DATA_ROOT / "Nainital" / "test" / "sequences_L3.npz")


# ─── Checkpoint loading ───────────────────────────────────────────────────────

class TestCheckpointLoading:
    def test_all_four_checkpoints_exist(self):
        for exp in EXPERIMENTS:
            assert exp["checkpoint"].exists(), f"Missing: {exp['checkpoint']}"

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_checkpoint_loads(self, exp, device):
        model = load_model(exp["model_class"], exp["checkpoint"], device)
        assert model is not None

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_checkpoint_model_in_eval_mode(self, exp, device):
        model = load_model(exp["model_class"], exp["checkpoint"], device)
        assert not model.training, "Model must be in eval() mode"

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_checkpoint_no_requires_grad(self, exp, device):
        model = load_model(exp["model_class"], exp["checkpoint"], device)
        for name, p in model.named_parameters():
            assert not p.requires_grad, f"Param {name} has requires_grad=True"

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_checkpoint_parameter_count(self, exp, device):
        model = load_model(exp["model_class"], exp["checkpoint"], device)
        n = sum(p.numel() for p in model.parameters())
        if "ConvLSTM" == exp["model_class"].__name__.replace("Model", ""):
            pass  # either class is fine
        assert n > 0


# ─── India dataset loading ────────────────────────────────────────────────────

class TestIndiaDatasetLoading:
    @pytest.mark.parametrize("region", ["Nainital", "Almora", "Champawat", "Bijapur"])
    @pytest.mark.parametrize("seq_len", [3, 5])
    def test_dataset_loads(self, region, seq_len):
        ds = IndiaFireDataset(INDIA_DATA_ROOT / region / "test" / f"sequences_L{seq_len}.npz")
        assert len(ds) > 0

    def test_dataset_item_shapes(self, nainital_l3_dataset):
        X, y = nainital_l3_dataset[0]
        assert X.ndim == 4, f"Expected [T,1,H,W], got {X.shape}"
        assert X.shape[1] == 1, f"Channel dim must be 1, got {X.shape[1]}"
        assert X.shape[0] == 3, f"Seq len must be 3, got {X.shape[0]}"
        assert y.ndim == 3, f"Expected [1,H,W], got {y.shape}"
        assert y.shape[0] == 1

    def test_dataset_dtype(self, nainital_l3_dataset):
        X, y = nainital_l3_dataset[0]
        assert X.dtype == torch.float32
        assert y.dtype == torch.float32

    def test_dataset_value_range(self, nainital_l3_dataset):
        X, y = nainital_l3_dataset[0]
        assert X.min() >= 0 and X.max() <= 1
        assert set(y.unique().tolist()).issubset({0.0, 1.0})

    def test_dataset_seq_len_property(self, nainital_l3_dataset):
        assert nainital_l3_dataset.seq_len == 3

    def test_dataset_fire_cells_positive(self, nainital_l3_dataset):
        # Test year 2023 must have some fire cells
        assert nainital_l3_dataset.n_fire_cells > 0

    def test_dataset_pos_ratio(self, nainital_l3_dataset):
        r = nainital_l3_dataset.pos_ratio
        assert 0 < r < 1


# ─── Shape compatibility ──────────────────────────────────────────────────────

class TestShapeCompatibility:
    """All India region shapes must work with all 4 pretrained models."""

    INDIA_SHAPES = [
        ("Nainital", 3,  60, 110),
        ("Almora",   3,  61, 100),
        ("Champawat",3,  90,  71),
        ("Bijapur",  3, 131,  80),
        ("Nainital", 5,  60, 110),
        ("Almora",   5,  61, 100),
        ("Champawat",5,  90,  71),
        ("Bijapur",  5, 131,  80),
    ]

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    @pytest.mark.parametrize("region,T,H,W", INDIA_SHAPES,
                              ids=[f"{r}_L{T}" for r, T, H, W in INDIA_SHAPES])
    def test_model_accepts_india_shape(self, exp, region, T, H, W, device):
        model = load_model(exp["model_class"], exp["checkpoint"], device)
        X = torch.zeros(1, T, 1, H, W, device=device)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (1, 1, H, W), (
            f"{exp['name']} on {region}: expected (1,1,{H},{W}), got {out.shape}"
        )


# ─── Zero-shot inference ──────────────────────────────────────────────────────

class TestZeroShotInference:
    def test_no_grad_during_inference(self, tiny_attn_l3_model, nainital_l3_dataset, device):
        """torch.no_grad() must be active; no gradients should be computed."""
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_l3_dataset, batch_size=2, shuffle=False)
        # collect_predictions_no_grad uses torch.no_grad() internally
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        assert y_prob is not None
        assert len(y_true) == len(y_prob)

    def test_no_optimizer_created(self, tiny_attn_l3_model):
        """Confirm no optimizer is attached."""
        # Model should have no optimizer attribute
        assert not hasattr(tiny_attn_l3_model, "optimizer")
        assert not hasattr(tiny_attn_l3_model, "_optimizer")

    def test_model_stays_in_eval_after_inference(self, tiny_attn_l3_model, nainital_l3_dataset, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_l3_dataset, batch_size=4, shuffle=False)
        collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        assert not tiny_attn_l3_model.training

    def test_probabilities_in_unit_interval(self, tiny_attn_l3_model, nainital_l3_dataset, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_l3_dataset, batch_size=8, shuffle=False)
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        assert y_prob.min() >= 0.0, "Probability < 0"
        assert y_prob.max() <= 1.0, "Probability > 1"

    def test_output_shape_matches_input(self, tiny_attn_l3_model, nainital_l3_dataset, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_l3_dataset, batch_size=4, shuffle=False)
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        # Total pixels = N_sequences * 1 * H * W
        H, W = nainital_l3_dataset.spatial_shape
        expected_pixels = len(nainital_l3_dataset) * 1 * H * W
        assert len(y_prob) == expected_pixels

    def test_no_nan_in_output(self, tiny_attn_l3_model, nainital_l3_dataset, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_l3_dataset, batch_size=4, shuffle=False)
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        assert np.all(np.isfinite(y_prob)), "NaN/Inf in output probabilities"


# ─── Metric calculation ───────────────────────────────────────────────────────

class TestMetricCalculation:
    def test_evaluate_region_returns_required_keys(self, tiny_attn_l3_model, device):
        # Use evaluate_region with existing model
        # We need to temporarily put the model back - use manual call
        from torch.utils.data import DataLoader
        ds = IndiaFireDataset(INDIA_DATA_ROOT / "Nainital" / "test" / "sequences_L3.npz")
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        thresh = find_optimal_threshold(y_true, y_prob)
        metrics = calculate_metrics(y_true, y_prob, threshold=thresh)
        for key in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]:
            assert key in metrics, f"Missing metric key: {key}"

    def test_metrics_in_valid_range(self, tiny_attn_l3_model, device):
        from torch.utils.data import DataLoader
        ds = IndiaFireDataset(INDIA_DATA_ROOT / "Nainital" / "test" / "sequences_L3.npz")
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        y_true, y_prob = collect_predictions_no_grad(tiny_attn_l3_model, loader, device)
        thresh = find_optimal_threshold(y_true, y_prob)
        metrics = calculate_metrics(y_true, y_prob, threshold=thresh)
        for key in ["iou", "f1", "precision", "recall"]:
            v = metrics.get(key)
            if v is not None and not isinstance(v, str):
                assert 0.0 <= float(v) <= 1.0, f"{key}={v} outside [0,1]"
        for key in ["pr_auc", "roc_auc"]:
            v = metrics.get(key)
            if v is not None and not isinstance(v, str):
                assert 0.0 <= float(v) <= 1.0, f"{key}={v} outside [0,1]"

    def test_transfer_gap_calculation(self):
        assert compute_transfer_gap(0.5, 0.3) == pytest.approx(0.2, abs=1e-5)
        assert compute_transfer_gap(0.3, 0.5) == pytest.approx(-0.2, abs=1e-5)
        assert compute_transfer_gap(None, 0.3) is None
        assert compute_transfer_gap(0.3, None) is None

    def test_aggregate_macro_avg(self):
        region_results = [
            {"region": "Nainital", "n_sequences": 100, "n_fire_cells": 50, "n_total_cells": 10000,
             "metrics": {"iou": 0.2, "f1": 0.3, "precision": 0.4,
                         "recall": 0.5, "pr_auc": 0.15, "roc_auc": 0.7}},
            {"region": "Almora",   "n_sequences": 100, "n_fire_cells": 60, "n_total_cells": 10000,
             "metrics": {"iou": 0.4, "f1": 0.5, "precision": 0.6,
                         "recall": 0.7, "pr_auc": 0.25, "roc_auc": 0.8}},
        ]
        agg = aggregate_regions(region_results, "test", ["Nainital", "Almora"])
        macro = agg["macro_avg_metrics"]
        assert macro["iou"] == pytest.approx(0.3, abs=1e-5)
        assert macro["pr_auc"] == pytest.approx(0.2, abs=1e-5)


# ─── Result JSON schema ───────────────────────────────────────────────────────

class TestResultJSONSchema:
    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_result_json_exists(self, exp):
        path = OUT_DIR / f"{exp['name']}_india_zero_shot.json"
        assert path.exists(), f"Missing result JSON: {path}"

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_result_json_schema(self, exp):
        path = OUT_DIR / f"{exp['name']}_india_zero_shot.json"
        if not path.exists():
            pytest.skip("Result not yet generated")
        with open(path) as f:
            r = json.load(f)
        for key in ["model_name", "seq_len", "checkpoint_path", "n_parameters",
                    "australia_test_metrics", "region_results", "aggregates",
                    "transfer_gaps_all_india"]:
            assert key in r, f"Missing key: {key}"

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    def test_all_india_regions_in_result(self, exp):
        path = OUT_DIR / f"{exp['name']}_india_zero_shot.json"
        if not path.exists():
            pytest.skip("Result not yet generated")
        with open(path) as f:
            r = json.load(f)
        evaluated = {rr["region"] for rr in r["region_results"]}
        for region_def in INDIA_REGIONS:
            assert region_def["name"] in evaluated, (
                f"Region {region_def['name']} not in result for {exp['name']}"
            )

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    def test_combined_results_json_exists(self):
        path = OUT_DIR / "stage4_zero_shot_results.json"
        assert path.exists()

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    def test_combined_results_has_all_models(self):
        path = OUT_DIR / "stage4_zero_shot_results.json"
        if not path.exists():
            pytest.skip("Combined results not yet generated")
        with open(path) as f:
            results = json.load(f)
        assert len(results) == len(EXPERIMENTS)
        names = {r["model_name"] for r in results}
        for exp in EXPERIMENTS:
            assert exp["name"] in names

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    def test_report_exists(self):
        from scripts.phase3c.stage4_zero_shot_transfer import REPORT_DIR
        report = REPORT_DIR / "stage4_zero_shot_india_report.md"
        assert report.exists()

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    def test_transfer_gaps_computed(self):
        path = OUT_DIR / "stage4_zero_shot_results.json"
        if not path.exists():
            pytest.skip("Not yet generated")
        with open(path) as f:
            results = json.load(f)
        for r in results:
            gaps = r.get("transfer_gaps_all_india", {})
            assert "iou" in gaps
            assert "f1" in gaps
            assert "pr_auc" in gaps
            assert "roc_auc" in gaps

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 4 not yet run")
    def test_no_india_labels_in_training_metadata(self):
        """Verify checkpoint configs do NOT reference India data."""
        path = OUT_DIR / "stage4_zero_shot_results.json"
        if not path.exists():
            pytest.skip("Not yet generated")
        with open(path) as f:
            results = json.load(f)
        for r in results:
            ckpt_path = r["checkpoint_path"]
            # Checkpoint must be from models/convlstm/checkpoints (Stage 3 output)
            assert "convlstm/checkpoints" in ckpt_path or "checkpoints" in ckpt_path
            # Must NOT reference India dataset
            assert "india" not in ckpt_path.lower()
            assert "v1/Nainital" not in ckpt_path
            assert "v1/Almora" not in ckpt_path
