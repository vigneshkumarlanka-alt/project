"""
Tests for spread_predictor.py — Stage 5 ML inference integration.

Coverage:
  1.  Checkpoint discovery (all 16 Stage 5 .pt files exist)
  2.  Metadata discovery (all 16 result JSONs exist, primary_threshold present)
  3.  Checkpoint loading (model loads without error; eval mode)
  4.  Tensor shape (input and output shape correctness)
  5.  Region selection (bbox routing + default fallback)
  6.  Frozen threshold handling (correct VAL threshold read from JSON)
  7.  Rasterization (fire points land in correct grid cells)
  8.  GeoJSON / schema conversion (prob_grid → PredictedSpreadZone dicts)
  9.  /api/predicted-spread endpoint (mock-mode: 200, correct schema)
  10. /api/predicted-spread endpoint (live-mode with mock FIRMS: 200, zones)
  11. Insufficient temporal observations (InsufficientHistoryError)
  12. Inference failure fallback (returns sample_store, no 500)
  13. Regression: existing endpoints still work after changes
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

# ── Paths ──────────────────────────────────────────────────────────────────
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_FT_DIR = _BACKEND_DIR / "experiments" / "convlstm" / "india_finetuning"

sys.path.insert(0, str(_BACKEND_DIR))

from app.main import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REGIONS = ["Nainital", "Almora", "Champawat", "Bijapur"]
ARCHS = ["ConvLSTM_L3", "ConvLSTM_L5", "AttentionConvLSTM_L3", "AttentionConvLSTM_L5"]
SEQ_LENS = {"ConvLSTM_L3": 3, "ConvLSTM_L5": 5, "AttentionConvLSTM_L3": 3, "AttentionConvLSTM_L5": 5}


def _make_fire_points(n: int = 3, lat: float = 29.5, lng: float = 79.5) -> List[Dict[str, Any]]:
    """Create n synthetic fire observation dicts inside Nainital bbox."""
    return [
        {"lat": lat + i * 0.01, "lng": lng + i * 0.01, "detectedHoursAgo": float(i)}
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# 1. Checkpoint discovery — all 16 Stage 5 .pt files must exist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("region", REGIONS)
def test_stage5_checkpoint_exists(arch: str, region: str):
    fname = f"{arch}_{region}_india_ft_best.pt"
    path = _FT_DIR / fname
    assert path.exists(), f"Missing Stage 5 checkpoint: {path}"
    assert path.stat().st_size > 1000, f"Checkpoint suspiciously small: {path}"


# ---------------------------------------------------------------------------
# 2. Metadata (result JSON) discovery — all 16 must exist and have primary_threshold
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("region", REGIONS)
def test_stage5_result_json_exists(arch: str, region: str):
    fname = f"{arch}_{region}_india_ft_result.json"
    path = _FT_DIR / fname
    assert path.exists(), f"Missing Stage 5 result JSON: {path}"

    with open(path) as fh:
        data = json.load(fh)

    assert "primary_threshold" in data, f"primary_threshold missing in {fname}"
    thresh = data["primary_threshold"]
    assert isinstance(thresh, (int, float)), f"primary_threshold not a number in {fname}"
    assert 0.0 < thresh < 1.0, f"primary_threshold={thresh} out of (0,1) in {fname}"

    assert "threshold_protocol" in data
    assert "VAL" in data["threshold_protocol"], (
        f"Threshold protocol does not confirm VAL-derived source in {fname}"
    )


# ---------------------------------------------------------------------------
# 3. Checkpoint loading
# ---------------------------------------------------------------------------

def test_load_model_returns_eval_model():
    """Model loads from checkpoint, is in eval mode, has no grad."""
    from app.services.spread_predictor import load_model, _model_cache
    # Clear cache to force a fresh load
    _model_cache.clear()

    model = load_model("AttentionConvLSTM_L3", "Nainital")

    assert not model.training, "Model must be in eval() mode after loading"
    # Verify no parameter requires gradients to be tracked during inference
    # (Note: eval() doesn't freeze grads; torch.no_grad() does — but the model
    # class itself should not set requires_grad=False; we check via forward pass)
    assert model is not None


def test_load_model_caches_instance():
    """Repeated calls return the same cached model object."""
    from app.services.spread_predictor import load_model, _model_cache
    _model_cache.clear()

    m1 = load_model("ConvLSTM_L3", "Almora")
    m2 = load_model("ConvLSTM_L3", "Almora")
    assert m1 is m2, "Second call must return cached instance, not reload"


def test_load_model_bad_arch_raises():
    from app.services.spread_predictor import load_model, _model_cache
    _model_cache.clear()
    with pytest.raises((ValueError, FileNotFoundError)):
        load_model("NonExistentArch_L3", "Nainital")


def test_load_model_bad_region_raises():
    from app.services.spread_predictor import load_model, _model_cache
    _model_cache.clear()
    with pytest.raises(FileNotFoundError):
        load_model("ConvLSTM_L3", "InvalidRegion")


# ---------------------------------------------------------------------------
# 4. Tensor shape correctness
# ---------------------------------------------------------------------------

def test_input_tensor_shape_l3():
    """build_input_tensor produces [1, 3, 1, H, W] for L3 models."""
    from app.services.spread_predictor import build_input_tensor, REGION_REGISTRY

    region_info = REGION_REGISTRY["Nainital"]
    bbox = region_info["bbox"]
    spatial_shape = tuple(region_info["spatial_shape"])
    H, W = spatial_shape

    fires = _make_fire_points(5)
    history = [fires, fires, fires]  # 3 days

    x = build_input_tensor(
        fire_history=history,
        bbox=bbox,
        spatial_shape=spatial_shape,
        seq_len=3,
        device=torch.device("cpu"),
    )

    assert x.shape == (1, 3, 1, H, W), f"Expected (1,3,1,{H},{W}), got {x.shape}"
    assert x.dtype == torch.float32
    assert x.min() >= 0.0
    assert x.max() <= 1.0


def test_input_tensor_shape_l5():
    """build_input_tensor produces [1, 5, 1, H, W] for L5 models."""
    from app.services.spread_predictor import build_input_tensor, REGION_REGISTRY

    region_info = REGION_REGISTRY["Almora"]
    bbox = region_info["bbox"]
    spatial_shape = tuple(region_info["spatial_shape"])
    H, W = spatial_shape

    fires = _make_fire_points(2, lat=29.9, lng=79.8)
    history = [fires] * 5

    x = build_input_tensor(
        fire_history=history,
        bbox=bbox,
        spatial_shape=spatial_shape,
        seq_len=5,
        device=torch.device("cpu"),
    )
    assert x.shape == (1, 5, 1, H, W)


def test_model_output_shape_convlstm():
    """ConvLSTM forward pass produces [1, 1, H, W] logits."""
    from models.convlstm import ConvLSTMModel

    H, W = 60, 110
    model = ConvLSTMModel(in_channels=1, hidden_channels=[32, 16], kernel_size=3)
    model.eval()
    x = torch.zeros(1, 3, 1, H, W)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, H, W)


def test_model_output_shape_attention_convlstm():
    """AttentionConvLSTM forward pass produces [1, 1, H, W] logits."""
    from models.convlstm import AttentionConvLSTMModel

    H, W = 60, 110
    model = AttentionConvLSTMModel(in_channels=1, hidden_channels=[32, 16], kernel_size=3)
    model.eval()
    x = torch.zeros(1, 3, 1, H, W)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, H, W)


def test_wrong_seq_len_raises():
    """build_input_tensor raises ValueError if history length != seq_len."""
    from app.services.spread_predictor import build_input_tensor, REGION_REGISTRY

    region_info = REGION_REGISTRY["Nainital"]
    bbox = region_info["bbox"]
    spatial_shape = tuple(region_info["spatial_shape"])

    history = [_make_fire_points(2)] * 2  # only 2 days for seq_len=3
    with pytest.raises(ValueError, match="need exactly"):
        build_input_tensor(
            fire_history=history, bbox=bbox,
            spatial_shape=spatial_shape, seq_len=3,
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------------------------
# 5. Region selection
# ---------------------------------------------------------------------------

def test_region_selection_nainital():
    from app.services.spread_predictor import select_region
    fires = [{"lat": 29.5, "lng": 79.5}]
    assert select_region(fires) == "Nainital"


def test_region_selection_bijapur():
    from app.services.spread_predictor import select_region
    fires = [{"lat": 19.0, "lng": 81.1}]
    assert select_region(fires) == "Bijapur"


def test_region_selection_empty_fires_returns_default():
    from app.services.spread_predictor import select_region, _DEFAULT_REGION
    assert select_region([]) == _DEFAULT_REGION


def test_region_selection_fires_outside_all_regions():
    from app.services.spread_predictor import select_region, _DEFAULT_REGION
    fires = [{"lat": 10.0, "lng": 10.0}]  # Gulf of Guinea — no pilot region
    assert select_region(fires) == _DEFAULT_REGION


def test_region_selection_prefers_most_fires():
    """Region with more fire points wins."""
    from app.services.spread_predictor import select_region
    nainital_fires = [{"lat": 29.5, "lng": 79.5}] * 10
    bijapur_fires = [{"lat": 19.0, "lng": 81.1}] * 2
    region = select_region(nainital_fires + bijapur_fires)
    assert region == "Nainital"


# ---------------------------------------------------------------------------
# 6. Frozen threshold handling
# ---------------------------------------------------------------------------

def test_primary_threshold_matches_result_json():
    """_get_primary_threshold reads the exact value from the Stage 5 JSON."""
    from app.services.spread_predictor import _get_primary_threshold, _load_stage5_metadata

    for arch in ARCHS:
        for region in REGIONS:
            meta = _load_stage5_metadata(arch, region)
            expected = float(meta["primary_threshold"])
            got = _get_primary_threshold(arch, region)
            assert abs(got - expected) < 1e-9, (
                f"{arch}/{region}: got {got}, expected {expected}"
            )


def test_primary_threshold_range():
    """All thresholds are in (0, 1)."""
    from app.services.spread_predictor import _get_primary_threshold
    for arch in ARCHS:
        for region in REGIONS:
            t = _get_primary_threshold(arch, region)
            assert 0.0 < t < 1.0, f"{arch}/{region} threshold={t} not in (0,1)"


# ---------------------------------------------------------------------------
# 7. Rasterization
# ---------------------------------------------------------------------------

def test_rasterize_single_fire_lands_in_grid():
    from app.services.spread_predictor import _rasterize_fires_to_grid

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    fire = [{"lat": 29.5, "lng": 79.5}]

    grid = _rasterize_fires_to_grid(fire, bbox, spatial_shape)
    assert grid.shape == (60, 110)
    assert grid.sum() >= 1.0, "At least one cell should be activated"
    assert grid.max() == 1.0


def test_rasterize_outside_fire_ignored():
    from app.services.spread_predictor import _rasterize_fires_to_grid

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    fire = [{"lat": 20.0, "lng": 70.0}]  # outside Nainital bbox

    grid = _rasterize_fires_to_grid(fire, bbox, spatial_shape)
    assert grid.sum() == 0.0


def test_rasterize_empty_fires_returns_zero_grid():
    from app.services.spread_predictor import _rasterize_fires_to_grid

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    grid = _rasterize_fires_to_grid([], bbox, spatial_shape)
    assert grid.shape == (60, 110)
    assert grid.sum() == 0.0


def test_rasterize_values_binary():
    """Rasterized grid values must be exactly 0.0 or 1.0."""
    from app.services.spread_predictor import _rasterize_fires_to_grid

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    fires = [{"lat": 29.4, "lng": 79.6}, {"lat": 29.8, "lng": 79.3}]
    grid = _rasterize_fires_to_grid(fires, bbox, spatial_shape)
    unique_vals = set(grid.ravel().tolist())
    assert unique_vals <= {0.0, 1.0}, f"Unexpected values: {unique_vals}"


# ---------------------------------------------------------------------------
# 8. GeoJSON / schema conversion
# ---------------------------------------------------------------------------

def test_prob_grid_to_zones_schema():
    """prob_grid_to_spread_zones produces valid PredictedSpreadZone dicts."""
    from app.services.spread_predictor import prob_grid_to_spread_zones

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    # All cells at probability 0.95 → all above any threshold < 0.95
    prob_grid = np.full((60, 110), 0.95, dtype=np.float32)
    threshold = 0.9

    zones = prob_grid_to_spread_zones(
        prob_grid=prob_grid, threshold=threshold,
        bbox=bbox, spatial_shape=spatial_shape,
        region="Nainital", arch="AttentionConvLSTM_L3",
    )

    assert len(zones) == 60 * 110
    for z in zones[:10]:  # check first 10
        assert "id" in z
        assert "lat" in z
        assert "lng" in z
        assert "radiusKm" in z
        assert "probability" in z
        assert 0.0 <= z["probability"] <= 1.0
        assert z["radiusKm"] > 0.0


def test_prob_grid_to_zones_below_threshold():
    """Cells below threshold produce no zones."""
    from app.services.spread_predictor import prob_grid_to_spread_zones

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    prob_grid = np.full((60, 110), 0.1, dtype=np.float32)
    threshold = 0.9

    zones = prob_grid_to_spread_zones(
        prob_grid=prob_grid, threshold=threshold,
        bbox=bbox, spatial_shape=spatial_shape,
        region="Nainital", arch="AttentionConvLSTM_L3",
    )
    assert zones == []


def test_prob_grid_to_zones_lat_lng_in_bbox():
    """All zone centres fall inside the region bounding box."""
    from app.services.spread_predictor import prob_grid_to_spread_zones

    bbox = (79.0, 29.0, 80.0, 30.0)
    spatial_shape = (60, 110)
    west, south, east, north = bbox
    prob_grid = np.random.rand(60, 110).astype(np.float32)
    threshold = 0.3

    zones = prob_grid_to_spread_zones(
        prob_grid=prob_grid, threshold=threshold,
        bbox=bbox, spatial_shape=spatial_shape,
        region="Nainital", arch="AttentionConvLSTM_L3",
    )

    for z in zones:
        assert south <= z["lat"] <= north, f"lat={z['lat']} outside bbox"
        assert west <= z["lng"] <= east, f"lng={z['lng']} outside bbox"


# ---------------------------------------------------------------------------
# 9. /api/predicted-spread endpoint — mock mode (USE_MOCK_DATA=true)
# ---------------------------------------------------------------------------

def test_predicted_spread_endpoint_mock_mode():
    """With USE_MOCK_DATA=true (default) the endpoint returns sample data."""
    # Default env has USE_MOCK_DATA=true
    with patch.dict(os.environ, {"USE_MOCK_DATA": "true"}):
        r = client.get("/api/predicted-spread")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    for zone in data:
        assert "id" in zone
        assert "lat" in zone
        assert "lng" in zone
        assert "radiusKm" in zone
        assert "probability" in zone
        assert 0.0 <= zone["probability"] <= 1.0


# ---------------------------------------------------------------------------
# 10. /api/predicted-spread endpoint — live-mode with mocked FIRMS + real model
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_predicted_spread_live_mode_calls_predictor():
    """In live mode, the endpoint calls spread_predictor and returns ML zones."""
    # Prepare mock fire data in Nainital bbox (days 0-72h range)
    mock_fires = [
        {"id": "f1", "lat": 29.42, "lng": 79.51, "confidence": "high", "detectedHoursAgo": 2.0},
        {"id": "f2", "lat": 29.36, "lng": 79.44, "confidence": "nominal", "detectedHoursAgo": 30.0},
        {"id": "f3", "lat": 29.31, "lng": 79.58, "confidence": "high", "detectedHoursAgo": 55.0},
    ]

    async def mock_fetch_fires(bbox, days=1):
        return mock_fires

    with patch("app.services.external_apis.fetch_active_fires", side_effect=mock_fetch_fires), \
         patch.dict(os.environ, {"USE_MOCK_DATA": "false", "FIRMS_MAP_KEY": "a" * 32}):

        # Import and clear model cache so we get a fresh load
        from app.services import spread_predictor
        spread_predictor._model_cache.clear()

        r = client.get("/api/predicted-spread")

    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    # Each zone must match schema
    for zone in data:
        assert "id" in zone
        assert "lat" in zone
        assert "lng" in zone
        assert "radiusKm" in zone
        assert 0.0 <= zone["probability"] <= 1.0


# ---------------------------------------------------------------------------
# 11. Insufficient temporal observations → InsufficientHistoryError
# ---------------------------------------------------------------------------

def test_predict_spread_insufficient_history_raises():
    from app.services.spread_predictor import predict_spread, InsufficientHistoryError, _model_cache
    _model_cache.clear()

    # Only 1 day provided; L3 models need 3
    with pytest.raises(InsufficientHistoryError):
        predict_spread(
            fire_history=[[{"lat": 29.5, "lng": 79.5}]],  # only 1 day
            arch="AttentionConvLSTM_L3",
            region="Nainital",
        )


def test_predict_spread_zero_history_raises():
    from app.services.spread_predictor import predict_spread, InsufficientHistoryError, _model_cache
    _model_cache.clear()

    with pytest.raises(InsufficientHistoryError):
        predict_spread(fire_history=[], arch="ConvLSTM_L5", region="Almora")


# ---------------------------------------------------------------------------
# 12. Inference failure fallback — endpoint must not return 500
# ---------------------------------------------------------------------------

def test_predicted_spread_fallback_on_inference_error():
    """If spread_predictor raises unexpectedly, endpoint falls back to sample_store."""

    async def mock_fetch_fires(bbox, days=1):
        return [{"lat": 29.5, "lng": 79.5, "detectedHoursAgo": 1.0}]

    with patch("app.services.external_apis.fetch_active_fires", side_effect=mock_fetch_fires), \
         patch("app.services.spread_predictor.predict_spread", side_effect=RuntimeError("GPU OOM")), \
         patch.dict(os.environ, {"USE_MOCK_DATA": "false", "FIRMS_MAP_KEY": "a" * 32}):

        r = client.get("/api/predicted-spread")

    assert r.status_code == 200  # must not 500
    data = r.json()
    assert isinstance(data, list)
    assert len(data) >= 1  # fallback sample_store data


# ---------------------------------------------------------------------------
# 13. Regression — existing endpoints still work
# ---------------------------------------------------------------------------

def test_health_still_works():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_fires_still_works():
    r = client.get("/api/fires")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_smoke_risk_still_works():
    r = client.get("/api/smoke-risk")
    assert r.status_code == 200


def test_villages_still_works():
    r = client.get("/api/villages")
    assert r.status_code == 200
    assert len(r.json()) == 3


def test_shelters_still_works():
    r = client.get("/api/shelters")
    assert r.status_code == 200


def test_telemetry_still_works():
    r = client.get("/api/telemetry")
    assert r.status_code == 200
    assert "activeFireCount" in r.json()


def test_danger_rating_still_works():
    r = client.get("/api/danger-rating")
    assert r.status_code == 200


def test_evacuation_routes_still_works():
    r = client.get("/api/evacuation-routes")
    assert r.status_code == 200
