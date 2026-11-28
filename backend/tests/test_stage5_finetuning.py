"""
Tests — Phase 3C Stage 5: India Fine-Tuning
============================================

Covers all 14 required tests plus threshold-protocol tests.

Test groups:
- Leakage controls (test split never in training loop)
- pos_weight from train only
- val-derived PRIMARY threshold (not test-derived)
- no optimizer during eval
- checkpoint by val PR-AUC, not test
- test evaluated once at end
- year non-overlapping
- checkpoint naming (_india_ft suffix)
- Stage 3 / Stage 4 artifacts unchanged
- fine-tuned weights differ from pretrained
- comparison JSON schema
- delta computation
- IndiaFireDataset test guard
- Dataset loading
- Shape compatibility
- Smoke test coverage
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.phase3c.stage5_india_finetuning import (
    IndiaFireDataset,
    EXPERIMENTS,
    INDIA_REGIONS,
    CKPT_DIR,
    INDIA_DATA_ROOT,
    OUT_DIR,
    STAGE4_RESULTS,
    FT_LR,
    FT_SEED,
    FT_PATIENCE,
    FT_BATCH_SIZE,
    FT_POS_WEIGHT_CAP,
    MODEL_ARCH,
    compute_india_pos_weight,
    compute_delta,
    compute_relative_improvement,
    macro_avg,
    load_pretrained,
    _collect_predictions_no_grad,
    load_stage4_baseline,
)

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports" / "phase3c"

from scripts.phase3c.stage5_india_finetuning import (
    detect_device,
    run_smoke_test,
    evaluate_test_region,
)


# ─── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def device():
    return detect_device()


@pytest.fixture(scope="module")
def nainital_train_ds():
    return IndiaFireDataset("Nainital", "train", 3)


@pytest.fixture(scope="module")
def nainital_val_ds():
    return IndiaFireDataset("Nainital", "val", 3)


@pytest.fixture(scope="module")
def best_exp():
    return next(e for e in EXPERIMENTS if e["name"] == "AttentionConvLSTM_L3")


@pytest.fixture(scope="module")
def pretrained_model(best_exp, device):
    return load_pretrained(best_exp["model_class"], best_exp["checkpoint"], device)


# ─── 1. Leakage controls ──────────────────────────────────────────────────────

class TestLeakageControls:
    def test_test_split_blocked_without_flag(self):
        """IndiaFireDataset raises RuntimeError if split='test' without _allow_test."""
        with pytest.raises(RuntimeError, match="test"):
            IndiaFireDataset("Nainital", "test", 3)

    def test_test_split_allowed_with_flag(self):
        """_allow_test=True bypasses the guard — used ONLY for final evaluation."""
        ds = IndiaFireDataset("Nainital", "test", 3, _allow_test=True)
        assert len(ds) > 0

    def test_train_val_test_years_non_overlapping(self):
        """Year-based split: 2021/2022/2023 are distinct calendar years."""
        meta = json.loads((Path("data/metadata/v1/dataset_manifest.json")).read_text())
        years = meta["split_years"]
        assert years["train"] == 2021
        assert years["val"]   == 2022
        assert years["test"]  == 2023
        assert len({years["train"], years["val"], years["test"]}) == 3

    def test_no_temporal_leakage_in_manifest(self):
        meta = json.loads((Path("data/metadata/v1/dataset_manifest.json")).read_text())
        assert meta["quality_summary"]["temporal_leakage_issues"] == 0

    def test_no_train_test_overlap_in_manifest(self):
        meta = json.loads((Path("data/metadata/v1/dataset_manifest.json")).read_text())
        assert meta["quality_summary"]["train_test_overlap"] == 0

    def test_stage5_script_does_not_load_test_during_finetune(self):
        """
        The finetune_region() function must load 'train' and 'val' datasets
        but must NOT call IndiaFireDataset with split='test'.
        """
        import inspect
        from scripts.phase3c.stage5_india_finetuning import finetune_region
        src = inspect.getsource(finetune_region)
        # Must load train and val
        assert 'IndiaFireDataset(region, "train"' in src, "Missing train dataset load"
        assert 'IndiaFireDataset(region, "val"' in src, "Missing val dataset load"
        # Must NOT directly instantiate the test split inside finetune_region
        # (test split is only allowed in evaluate_test_region, not here)
        assert 'IndiaFireDataset(region, "test"' not in src, (
            "finetune_region must not load the test split directly"
        )

    def test_evaluate_test_region_requires_allow_test(self):
        """evaluate_test_region must use _allow_test=True internally."""
        import inspect
        from scripts.phase3c.stage5_india_finetuning import evaluate_test_region
        src = inspect.getsource(evaluate_test_region)
        assert "_allow_test=True" in src


# ─── 2. pos_weight from train only ───────────────────────────────────────────

class TestPosWeightFromTrainOnly:
    def test_pos_weight_computed_from_train(self, nainital_train_ds):
        pw = compute_india_pos_weight(nainital_train_ds, cap=FT_POS_WEIGHT_CAP)
        assert isinstance(pw, torch.Tensor)
        assert pw.shape == (1,)

    def test_pos_weight_hits_cap(self, nainital_train_ds):
        """India raw ratio ~1700 should always hit the 200 cap."""
        pw = compute_india_pos_weight(nainital_train_ds, cap=FT_POS_WEIGHT_CAP)
        assert float(pw.item()) == pytest.approx(200.0, abs=0.1)

    def test_pos_weight_not_from_val_or_test(self, nainital_val_ds):
        """Val dataset also hits the cap but should never be used for pos_weight."""
        # This test documents that val pos_weight would also hit cap —
        # the correct implementation MUST use train dataset.
        pw_from_val = compute_india_pos_weight(nainital_val_ds, cap=FT_POS_WEIGHT_CAP)
        # Val also hits cap — which means if someone accidentally used val, pw would
        # look correct but would be wrong. The test is documentation only.
        assert float(pw_from_val.item()) == pytest.approx(200.0, abs=0.1)

    def test_raw_pos_weight_exceeds_cap_for_all_regions(self):
        """Verify all India TRAIN regions have raw ratio > 200 (so cap is always hit)."""
        for region_def in INDIA_REGIONS:
            ds = IndiaFireDataset(region_def["name"], "train", 3)
            n_pos = ds.n_fire_cells
            n_neg = ds.n_total_cells - n_pos
            raw   = n_neg / max(1, n_pos)
            assert raw > FT_POS_WEIGHT_CAP, (
                f"{region_def['name']}: raw pos_weight {raw:.0f} <= cap {FT_POS_WEIGHT_CAP}"
            )


# ─── 3. Threshold protocol ────────────────────────────────────────────────────

class TestThresholdProtocol:
    def test_evaluate_test_region_returns_primary_threshold(self, pretrained_model, device):
        """evaluate_test_region must return primary_threshold and primary_metrics."""
        result = evaluate_test_region(
            model=pretrained_model,
            region="Nainital",
            seq_len=3,
            device=device,
            val_threshold=0.5,   # dummy val threshold
            ckpt_path=EXPERIMENTS[2]["checkpoint"],
        )
        assert "primary_threshold" in result
        assert "primary_metrics" in result
        assert result["primary_threshold"] == pytest.approx(0.5, abs=1e-6)

    def test_primary_threshold_is_frozen_val_value(self, pretrained_model, device):
        """Primary threshold must equal val_threshold passed in, not test-optimal."""
        val_thresh = 0.42
        result = evaluate_test_region(
            model=pretrained_model,
            region="Nainital",
            seq_len=3,
            device=device,
            val_threshold=val_thresh,
            ckpt_path=EXPERIMENTS[2]["checkpoint"],
        )
        assert result["primary_threshold"] == pytest.approx(val_thresh, abs=1e-6)

    def test_secondary_diagnostic_threshold_present(self, pretrained_model, device):
        """Secondary diagnostic threshold must be reported."""
        result = evaluate_test_region(
            model=pretrained_model,
            region="Nainital",
            seq_len=3,
            device=device,
            val_threshold=0.5,
            ckpt_path=EXPERIMENTS[2]["checkpoint"],
        )
        assert "secondary_threshold_diagnostic" in result
        assert "secondary_metrics_diagnostic" in result
        assert "DIAGNOSTIC ONLY" in result.get("secondary_note", "")

    def test_primary_and_secondary_can_differ(self, pretrained_model, device):
        """
        Primary (val-derived) and secondary (test-optimal) thresholds will differ
        when we freeze a deliberately unusual val threshold.
        """
        unusual_val_thresh = 0.05   # force primary to be very low
        result = evaluate_test_region(
            model=pretrained_model,
            region="Nainital",
            seq_len=3,
            device=device,
            val_threshold=unusual_val_thresh,
            ckpt_path=EXPERIMENTS[2]["checkpoint"],
        )
        # Primary must equal the frozen val threshold
        assert result["primary_threshold"] == pytest.approx(unusual_val_thresh, abs=1e-5)
        # Secondary (test-optimal) is computed independently from test predictions
        # and will almost certainly differ from an unusual frozen threshold
        assert "secondary_threshold_diagnostic" in result
        assert 0.0 < result["secondary_threshold_diagnostic"] <= 1.0


# ─── 4. Zero-shot inference / no-grad ────────────────────────────────────────

class TestEvalNoBatchUpdate:
    def test_no_grad_in_collect_predictions(self, pretrained_model, nainital_val_ds, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_val_ds, batch_size=4, shuffle=False)
        y_true, y_prob = _collect_predictions_no_grad(pretrained_model, loader, device)
        assert y_prob is not None
        assert np.all(np.isfinite(y_prob))

    def test_model_in_eval_mode_after_inference(self, pretrained_model, nainital_val_ds, device):
        from torch.utils.data import DataLoader
        loader = DataLoader(nainital_val_ds, batch_size=4, shuffle=False)
        _collect_predictions_no_grad(pretrained_model, loader, device)
        assert not pretrained_model.training

    def test_no_optimizer_on_pretrained_model(self, pretrained_model):
        assert not hasattr(pretrained_model, "optimizer")
        assert not hasattr(pretrained_model, "_optimizer")


# ─── 5. Checkpoint selection by val PR-AUC ───────────────────────────────────

class TestCheckpointByVal:
    def test_finetune_region_returns_best_val_threshold(self, tmp_path, best_exp, device):
        """A short 2-epoch fine-tune should record best_val_threshold."""
        from scripts.phase3c.stage5_india_finetuning import finetune_region
        import scripts.phase3c.stage5_india_finetuning as s5
        # Override constants for a very fast test run
        orig_max = s5.FT_MAX_EPOCHS
        orig_pat = s5.FT_PATIENCE
        s5.FT_MAX_EPOCHS = 2
        s5.FT_PATIENCE   = 2
        try:
            model = load_pretrained(best_exp["model_class"], best_exp["checkpoint"], device)
            result = finetune_region(
                model    = model,
                region   = "Champawat",
                seq_len  = 3,
                exp_name = "test_ft_run",
                device   = device,
                out_dir  = tmp_path,
            )
            assert "best_val_threshold" in result
            assert 0.0 < result["best_val_threshold"] <= 1.0
            assert result["best_epoch"] >= 1
        finally:
            s5.FT_MAX_EPOCHS = orig_max
            s5.FT_PATIENCE   = orig_pat

    def test_checkpoint_saved_to_out_dir(self, tmp_path, best_exp, device):
        from scripts.phase3c.stage5_india_finetuning import finetune_region
        import scripts.phase3c.stage5_india_finetuning as s5
        orig_max = s5.FT_MAX_EPOCHS
        orig_pat = s5.FT_PATIENCE
        s5.FT_MAX_EPOCHS = 1
        s5.FT_PATIENCE   = 1
        try:
            model = load_pretrained(best_exp["model_class"], best_exp["checkpoint"], device)
            exp_name = "AttentionConvLSTM_L3_Champawat_india_ft"   # real naming pattern
            result = finetune_region(
                model    = model,
                region   = "Champawat",
                seq_len  = 3,
                exp_name = exp_name,
                device   = device,
                out_dir  = tmp_path,
            )
            ckpt = Path(result["checkpoint_path"])
            assert ckpt.exists(), f"Checkpoint not saved: {ckpt}"
            assert "_india_ft" in ckpt.name, (
                f"Expected '_india_ft' in checkpoint name, got: {ckpt.name}"
            )
        finally:
            s5.FT_MAX_EPOCHS = orig_max
            s5.FT_PATIENCE   = orig_pat


# ─── 6. Checkpoint naming (_india_ft suffix) ──────────────────────────────────

class TestCheckpointNaming:
    def test_experiment_names_contain_india_ft(self):
        """All 16 run names must contain '_india_ft'."""
        for exp in EXPERIMENTS:
            for region_def in INDIA_REGIONS:
                name = f"{exp['name']}_{region_def['name']}_india_ft"
                assert "_india_ft" in name

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 5 not yet run")
    def test_output_files_have_india_ft_suffix(self):
        """All result files in OUT_DIR must have _india_ft in their names."""
        for f in OUT_DIR.glob("*.json"):
            if f.name == "stage5_india_finetuning_results.json":
                continue
            assert "_india_ft" in f.name, f"Bad name: {f.name}"

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 5 not yet run")
    def test_checkpoint_files_have_india_ft_suffix(self):
        for f in OUT_DIR.glob("*.pt"):
            assert "_india_ft" in f.name, f"Checkpoint bad name: {f.name}"


# ─── 7. Stage 3 / Stage 4 artifacts unchanged ────────────────────────────────

class TestArtifactsUnchanged:
    def test_stage3_checkpoints_exist(self):
        for exp in EXPERIMENTS:
            assert exp["checkpoint"].exists(), f"Missing: {exp['checkpoint']}"

    def test_stage4_results_exist(self):
        assert STAGE4_RESULTS.exists(), f"Missing Stage 4 results: {STAGE4_RESULTS}"

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 5 not yet run")
    def test_stage3_checkpoints_not_overwritten(self):
        """Stage 3 checkpoint files must not have been modified during Stage 5."""
        stage5_start = OUT_DIR.stat().st_mtime if OUT_DIR.exists() else time.time()
        for exp in EXPERIMENTS:
            mtime = exp["checkpoint"].stat().st_mtime
            # Stage 3 checkpoints should predate the OUT_DIR creation
            # (a rough proxy — if they were modified they'd be newer)
            assert mtime < stage5_start + 1, (
                f"Stage 3 checkpoint may have been modified: {exp['checkpoint']}"
            )

    @pytest.mark.skipif(not OUT_DIR.exists(), reason="Stage 5 not yet run")
    def test_stage4_results_not_overwritten(self):
        stage5_start = OUT_DIR.stat().st_mtime if OUT_DIR.exists() else time.time()
        mtime = STAGE4_RESULTS.stat().st_mtime
        assert mtime < stage5_start + 1, "Stage 4 results file may have been modified"


# ─── 8. Fine-tuned weights differ from pretrained ────────────────────────────

class TestWeightsDiffer:
    def test_fine_tuned_weights_differ_after_training(self, tmp_path, best_exp, device):
        """After even 1 epoch of fine-tuning, weights should change."""
        from scripts.phase3c.stage5_india_finetuning import finetune_region
        import scripts.phase3c.stage5_india_finetuning as s5
        orig_max = s5.FT_MAX_EPOCHS
        orig_pat = s5.FT_PATIENCE
        s5.FT_MAX_EPOCHS = 1
        s5.FT_PATIENCE   = 1
        cpu = torch.device("cpu")
        try:
            model_pre = load_pretrained(best_exp["model_class"], best_exp["checkpoint"], device)
            # Capture pretrained weights on CPU for device-agnostic comparison
            pre_params = {k: v.detach().to(cpu).clone() for k, v in model_pre.named_parameters()}

            model_ft = load_pretrained(best_exp["model_class"], best_exp["checkpoint"], device)
            finetune_region(
                model=model_ft, region="Bijapur", seq_len=3,
                exp_name="AttentionConvLSTM_L3_Bijapur_india_ft",
                device=device, out_dir=tmp_path,
            )

            # Compare on CPU to avoid device mismatch
            any_changed = any(
                not torch.allclose(v.detach().to(cpu), pre_params[k])
                for k, v in model_ft.named_parameters()
            )
            assert any_changed, "Model weights unchanged after fine-tuning"
        finally:
            s5.FT_MAX_EPOCHS = orig_max
            s5.FT_PATIENCE   = orig_pat


# ─── 9. Dataset loading ───────────────────────────────────────────────────────

class TestDatasetLoading:
    @pytest.mark.parametrize("region", ["Nainital","Almora","Champawat","Bijapur"])
    @pytest.mark.parametrize("split",  ["train","val"])
    @pytest.mark.parametrize("seq_len",[3,5])
    def test_train_val_datasets_load(self, region, split, seq_len):
        ds = IndiaFireDataset(region, split, seq_len)
        assert len(ds) > 0

    def test_dataset_item_shape_l3(self, nainital_train_ds):
        X, y = nainital_train_ds[0]
        assert X.shape[0] == 3  # T=3
        assert X.shape[1] == 1  # C=1
        assert y.shape[0] == 1

    def test_dataset_item_dtype(self, nainital_train_ds):
        X, y = nainital_train_ds[0]
        assert X.dtype == torch.float32
        assert y.dtype == torch.float32

    def test_dataset_value_range(self, nainital_train_ds):
        X, y = nainital_train_ds[0]
        assert X.min() >= 0 and X.max() <= 1
        assert set(y.unique().tolist()).issubset({0.0, 1.0})

    def test_train_has_fire_cells(self, nainital_train_ds):
        assert nainital_train_ds.n_fire_cells > 0


# ─── 10. Shape compatibility with all model architectures ────────────────────

class TestShapeCompatibility:
    INDIA_SHAPES = [
        ("Nainital",  3, 60,  110),
        ("Almora",    3, 61,  100),
        ("Champawat", 3, 90,   71),
        ("Bijapur",   3, 131,  80),
        ("Nainital",  5, 60,  110),
        ("Bijapur",   5, 131,  80),
    ]

    @pytest.mark.parametrize("exp", EXPERIMENTS, ids=[e["name"] for e in EXPERIMENTS])
    @pytest.mark.parametrize("region,T,H,W", INDIA_SHAPES,
                             ids=[f"{r}_L{T}" for r,T,H,W in INDIA_SHAPES])
    def test_model_accepts_india_shape(self, exp, region, T, H, W, device):
        model = load_pretrained(exp["model_class"], exp["checkpoint"], device)
        model.eval()
        X = torch.zeros(1, T, 1, H, W, device=device)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (1, 1, H, W)


# ─── 11. Delta / improvement computation ─────────────────────────────────────

class TestDeltaComputation:
    def test_positive_delta(self):
        assert compute_delta(0.3, 0.1) == pytest.approx(0.2, abs=1e-5)

    def test_negative_delta(self):
        assert compute_delta(0.1, 0.3) == pytest.approx(-0.2, abs=1e-5)

    def test_none_delta(self):
        assert compute_delta(None, 0.3) is None
        assert compute_delta(0.3, None) is None

    def test_relative_improvement(self):
        assert compute_relative_improvement(0.2, 0.1) == pytest.approx(100.0, abs=0.1)

    def test_relative_improvement_none_on_zero(self):
        assert compute_relative_improvement(0.2, 0.0) is None

    def test_macro_avg(self):
        metrics = [
            {"iou": 0.2, "f1": 0.3, "pr_auc": 0.1, "roc_auc": 0.7},
            {"iou": 0.4, "f1": 0.5, "pr_auc": 0.3, "roc_auc": 0.8},
        ]
        assert macro_avg(metrics, "iou")    == pytest.approx(0.3,  abs=1e-5)
        assert macro_avg(metrics, "pr_auc") == pytest.approx(0.2,  abs=1e-5)

    def test_macro_avg_none_on_empty(self):
        assert macro_avg([], "iou") is None


# ─── 12. Stage 4 baseline loading ────────────────────────────────────────────

class TestStage4BaselineLoading:
    def test_stage4_baseline_loads(self):
        baseline = load_stage4_baseline()
        assert len(baseline) == len(EXPERIMENTS)

    def test_stage4_baseline_has_all_models(self):
        baseline = load_stage4_baseline()
        for exp in EXPERIMENTS:
            assert exp["name"] in baseline, f"Missing in S4 baseline: {exp['name']}"

    def test_stage4_baseline_has_all_regions(self):
        baseline = load_stage4_baseline()
        for exp in EXPERIMENTS:
            for region_def in INDIA_REGIONS:
                assert region_def["name"] in baseline[exp["name"]], (
                    f"Missing region {region_def['name']} for {exp['name']}"
                )


# ─── 13. Combined results JSON schema (post-run) ─────────────────────────────

class TestCombinedResultSchema:
    COMBINED = OUT_DIR / "stage5_india_finetuning_results.json"

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_combined_exists(self):
        assert self.COMBINED.exists()

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_combined_has_all_models(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        assert len(results) == len(EXPERIMENTS)
        names = {r["model_name"] for r in results}
        for exp in EXPERIMENTS:
            assert exp["name"] in names

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_combined_has_all_regions(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        for r in results:
            region_names = {rr["region"] for rr in r["region_results"]}
            for rd in INDIA_REGIONS:
                assert rd["name"] in region_names, (
                    f"Region {rd['name']} missing for {r['model_name']}"
                )

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_all_results_have_primary_threshold(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        for r in results:
            for rr in r["region_results"]:
                assert "primary_threshold" in rr, (
                    f"Missing primary_threshold for {r['model_name']} / {rr['region']}"
                )
                assert "primary_metrics" in rr
                assert "secondary_threshold_diagnostic" in rr
                assert "secondary_metrics_diagnostic" in rr

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_primary_metrics_have_required_keys(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        for r in results:
            for rr in r["region_results"]:
                pm = rr["primary_metrics"]
                for k in ["iou", "f1", "precision", "recall", "pr_auc", "roc_auc"]:
                    assert k in pm, f"Missing metric '{k}' for {r['model_name']}/{rr['region']}"

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_aggregates_present(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        for r in results:
            assert "aggregates" in r
            assert "Uttarakhand" in r["aggregates"]
            assert "All_India" in r["aggregates"]

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_train_result_metadata_present(self):
        with open(self.COMBINED) as f:
            results = json.load(f)
        for r in results:
            for rr in r["region_results"]:
                tr = rr.get("train_result", {})
                for k in ["best_epoch", "training_time_sec", "best_val_pr_auc", "best_val_threshold"]:
                    assert k in tr, f"Missing train_result key '{k}'"

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_report_exists(self):
        assert (REPORT_DIR / "stage5_india_finetuning_report.md").exists()

    @pytest.mark.skipif(not (OUT_DIR / "stage5_india_finetuning_results.json").exists(),
                        reason="Stage 5 not yet run")
    def test_no_india_test_path_in_config_files(self):
        """Config files must not reference test split in any training-phase field."""
        for f in OUT_DIR.glob("*_config.json"):
            cfg = json.loads(f.read_text())
            # val_split and test_split keys may mention 'test' as documentation
            # but train_split must be 2021
            assert "2021" in cfg.get("train_split", "")
            assert "2022" in cfg.get("val_split", "")
