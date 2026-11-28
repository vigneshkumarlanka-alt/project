"""
Spread Predictor — FireSight AI
================================

Loads Stage 5 India fine-tuned ConvLSTM / AttentionConvLSTM checkpoints
and runs inference to produce predicted fire-spread probability zones.

Architecture selection
----------------------
AttentionConvLSTM_L3 is the default (MODEL_ARCH = "AttentionConvLSTM_L3").
Justification (from Stage 5 primary evaluation):

  Model                | Mean IoU | Mean F1  | Mean PR-AUC
  ---------------------|----------|----------|------------
  ConvLSTM_L3          |  0.0419  |  0.0794  |   0.0242
  ConvLSTM_L5          |  0.1062  |  0.1917  |   0.0594
  AttentionConvLSTM_L3 |  0.1278  |  0.2262  |   0.0805   ← BEST
  AttentionConvLSTM_L5 |  0.1083  |  0.1948  |   0.0693

AttentionConvLSTM_L3 achieves the best primary metrics while requiring
only seq_len=3 (3 historical daily frames), which is easier to satisfy
from live FIRMS observations than seq_len=5.

Threshold methodology
---------------------
Stage 5 methodology:
  PRIMARY threshold: frozen from India VAL at best epoch.
  SECONDARY (test-optimal): diagnostic only — NOT used here.

The VAL-derived threshold per region is loaded from the Stage 5 result JSON
files, NOT computed at inference time. This preserves the research methodology.

Input representation
--------------------
The models were trained on rasterized daily binary fire masks:
  - Shape: [B, T, 1, H, W]   (B=1, T=seq_len, C=1)
  - Values: float32 binary (0.0 / 1.0)
  - Each time step = 1 day of FIRMS hotspot detections
  - Spatial grid: per-region bounding box at fixed resolution
    (row=lat, col=lng, north→south direction)

Model checkpoint paths (Stage 5 fine-tuned):
  experiments/convlstm/india_finetuning/<arch>_<region>_india_ft_best.pt

Region bounding boxes (from Stage 5 config / sequence builder):
  Nainital:   bbox (west=79.0, south=29.0, east=80.0, north=30.0), 60×110 grid
  Almora:     bbox (west=79.3, south=29.4, east=80.3, north=30.4), 61×100 grid
  Champawat:  bbox (west=79.9, south=29.2, east=80.6, north=30.1), 90×71 grid
  Bijapur:    bbox (west=80.7, south=18.5, east=81.5, north=19.8), 131×80 grid

Grid resolution: approximately 0.01°/pixel (spatial resolution of training data).

Environment variables
---------------------
MODEL_ARCH      — architecture key (default: AttentionConvLSTM_L3)
USE_MOCK_DATA   — if "true", returns sample_store data (no model loaded)
FIRESIGHT_REGION — override region selection (optional)
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

logger = logging.getLogger("firesight.spread_predictor")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent  # backend/
_FT_DIR = _BACKEND_DIR / "experiments" / "convlstm" / "india_finetuning"
_MODELS_DIR = _BACKEND_DIR / "models" / "convlstm"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The configurable default architecture — change via MODEL_ARCH env var.
_DEFAULT_ARCH = os.getenv("MODEL_ARCH", "AttentionConvLSTM_L3")

# Minimum number of distinct observed days required to form a complete sequence.
# For L3 models: 3 days needed.  For L5 models: 5 days needed.
_SEQ_LEN_FOR_ARCH = {
    "ConvLSTM_L3": 3,
    "ConvLSTM_L5": 5,
    "AttentionConvLSTM_L3": 3,
    "AttentionConvLSTM_L5": 5,
}

# ---------------------------------------------------------------------------
# Region registry
# ---------------------------------------------------------------------------
# Each entry defines:
#   bbox:         (west_lng, south_lat, east_lng, north_lat)
#   spatial_shape:(n_rows, n_cols) — matches training grid exactly
#   center:       (lat, lng) — centroid for display / coverage check
#
# Spatial shapes come directly from Stage 5 result JSONs.
# Grid cell size ≈ (north-south span / n_rows) degrees per row.

REGION_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Nainital": {
        "bbox": (79.0, 29.0, 80.0, 30.0),
        "spatial_shape": (60, 110),
        "center": (29.5, 79.5),
    },
    "Almora": {
        "bbox": (79.3, 29.4, 80.3, 30.4),
        "spatial_shape": (61, 100),
        "center": (29.9, 79.8),
    },
    "Champawat": {
        "bbox": (79.9, 29.2, 80.6, 30.1),
        "spatial_shape": (90, 71),
        "center": (29.65, 80.25),
    },
    "Bijapur": {
        "bbox": (80.7, 18.5, 81.5, 19.8),
        "spatial_shape": (131, 80),
        "center": (19.15, 81.1),
    },
}

# Pilot dashboard region (used for default region when no fires observed)
_DEFAULT_REGION = os.getenv("FIRESIGHT_REGION", "Nainital")


# ---------------------------------------------------------------------------
# Stage 5 metadata loader
# ---------------------------------------------------------------------------

def _load_stage5_metadata(arch: str, region: str) -> Dict[str, Any]:
    """
    Load Stage 5 result JSON for the given architecture and region.

    Returns a dict with at least:
      primary_threshold: float  (VAL-derived, frozen)
      spatial_shape:     [H, W]
      seq_len:           int
    """
    fname = f"{arch}_{region}_india_ft_result.json"
    path = _FT_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Stage 5 result not found: {path}\n"
            f"Expected arch={arch!r}, region={region!r}"
        )
    with open(path) as fh:
        data = json.load(fh)
    return data


def _get_primary_threshold(arch: str, region: str) -> float:
    """
    Return the VAL-derived frozen threshold from Stage 5 results.

    This is the primary_threshold field, derived from find_optimal_threshold
    applied to the VAL split at the best training epoch.  Do NOT compute a
    threshold at inference time — that would violate the research methodology.
    """
    meta = _load_stage5_metadata(arch, region)
    thresh = meta.get("primary_threshold")
    if thresh is None:
        raise ValueError(
            f"primary_threshold missing from Stage 5 result for {arch}/{region}"
        )
    return float(thresh)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _build_model(arch: str) -> torch.nn.Module:
    """Instantiate the correct model class with the default hidden channels."""
    from models.convlstm import ConvLSTMModel, AttentionConvLSTMModel

    hidden_channels = [32, 16]  # matches training config (n_parameters ~65-70k)
    kernel_size = 3
    dropout = 0.0  # inference: no dropout

    if arch in ("ConvLSTM_L3", "ConvLSTM_L5"):
        model = ConvLSTMModel(
            in_channels=1,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
    elif arch in ("AttentionConvLSTM_L3", "AttentionConvLSTM_L5"):
        model = AttentionConvLSTMModel(
            in_channels=1,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown architecture: {arch!r}")

    return model


def _get_checkpoint_path(arch: str, region: str) -> Path:
    """Return the Stage 5 fine-tuned checkpoint path for arch + region."""
    fname = f"{arch}_{region}_india_ft_best.pt"
    path = _FT_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Stage 5 checkpoint not found: {path}\n"
            f"Expected arch={arch!r}, region={region!r}"
        )
    return path


# ---------------------------------------------------------------------------
# Model cache (lazy singleton per arch+region key)
# ---------------------------------------------------------------------------

_model_cache: Dict[Tuple[str, str], Any] = {}
_device: Optional[Any] = None


def _get_device():
    """Select inference device (MPS > CPU; no CUDA on this deployment)."""
    if not _TORCH_AVAILABLE or torch is None:
        raise ImportError("torch is not installed — spread prediction unavailable")
    global _device
    if _device is None:
        if torch.backends.mps.is_available():
            _device = torch.device("mps")
        else:
            _device = torch.device("cpu")
        logger.info("spread_predictor: using device %s", _device)
    return _device


def load_model(arch: str, region: str) -> torch.nn.Module:
    """
    Load and cache the Stage 5 checkpoint for arch+region.

    Models are loaded once per (arch, region) pair and reused across
    requests.  No gradient computation, always in eval() mode.
    """
    key = (arch, region)
    if key in _model_cache:
        return _model_cache[key]

    device = _get_device()
    checkpoint_path = _get_checkpoint_path(arch, region)

    model = _build_model(arch)
    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    _model_cache[key] = model
    logger.info(
        "spread_predictor: loaded %s/%s from %s on %s",
        arch, region, checkpoint_path.name, device,
    )
    return model


def warmup_default() -> None:
    """
    Optionally warm up the default model at startup to avoid first-request
    latency.  Silently skips if torch or checkpoint is unavailable.
    """
    arch = _DEFAULT_ARCH
    region = _DEFAULT_REGION
    try:
        load_model(arch, region)
        logger.info(
            "spread_predictor: warmup complete for %s/%s", arch, region
        )
    except Exception as exc:
        logger.warning(
            "spread_predictor: warmup failed for %s/%s — %s. "
            "Model will be loaded on first request.",
            arch, region, exc,
        )


# ---------------------------------------------------------------------------
# Region selection
# ---------------------------------------------------------------------------

def _point_in_bbox(lat: float, lng: float, bbox: Tuple[float, float, float, float]) -> bool:
    """True when (lat, lng) falls inside (west, south, east, north)."""
    west, south, east, north = bbox
    return south <= lat <= north and west <= lng <= east


def select_region(fire_points: List[Dict[str, Any]]) -> str:
    """
    Select the most appropriate pilot region based on fire observation coordinates.

    Strategy:
    1. Count how many fire points fall inside each region's bounding box.
    2. Return the region with the highest count.
    3. If no fires match any region, fall back to _DEFAULT_REGION (Nainital).
    """
    if not fire_points:
        logger.info("select_region: no fire points — defaulting to %s", _DEFAULT_REGION)
        return _DEFAULT_REGION

    counts: Dict[str, int] = {r: 0 for r in REGION_REGISTRY}
    for fp in fire_points:
        lat = float(fp.get("lat", fp.get("latitude", 0)))
        lng = float(fp.get("lng", fp.get("longitude", 0)))
        for region, info in REGION_REGISTRY.items():
            if _point_in_bbox(lat, lng, info["bbox"]):
                counts[region] += 1

    best_region = max(counts, key=lambda r: counts[r])
    if counts[best_region] == 0:
        logger.info(
            "select_region: no fires in any pilot region — defaulting to %s",
            _DEFAULT_REGION,
        )
        return _DEFAULT_REGION

    logger.info(
        "select_region: counts=%s → selected %s", counts, best_region
    )
    return best_region


# ---------------------------------------------------------------------------
# Input construction — rasterization
# ---------------------------------------------------------------------------

def _rasterize_fires_to_grid(
    fire_points: List[Dict[str, Any]],
    bbox: Tuple[float, float, float, float],
    spatial_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Rasterize a list of fire detection points onto a binary (H, W) grid.

    This reproduces the representation used during Stage 5 training:
    each pixel is 1.0 if at least one fire detection falls within it,
    0.0 otherwise.

    Grid layout (matches training sequence builder):
      - Rows increase from north to south (row 0 = northernmost row)
      - Columns increase from west to east (col 0 = westernmost column)

    Args:
        fire_points:   List of fire dicts with 'lat'/'lng' or
                       'latitude'/'longitude' keys.
        bbox:          (west, south, east, north)
        spatial_shape: (n_rows, n_cols)

    Returns:
        np.ndarray of shape (H, W), dtype float32, values in {0.0, 1.0}
    """
    west, south, east, north = bbox
    n_rows, n_cols = spatial_shape
    grid = np.zeros((n_rows, n_cols), dtype=np.float32)

    lat_span = north - south
    lng_span = east - west

    for fp in fire_points:
        lat = float(fp.get("lat", fp.get("latitude", float("nan"))))
        lng = float(fp.get("lng", fp.get("longitude", float("nan"))))
        if math.isnan(lat) or math.isnan(lng):
            continue
        if not (south <= lat <= north and west <= lng <= east):
            continue

        # Row: north→south, so row 0 is northernmost
        row = int((north - lat) / lat_span * n_rows)
        col = int((lng - west) / lng_span * n_cols)

        # Clamp to valid range
        row = max(0, min(row, n_rows - 1))
        col = max(0, min(col, n_cols - 1))
        grid[row, col] = 1.0

    return grid


def build_input_tensor(
    fire_history: List[List[Dict[str, Any]]],
    bbox: Tuple[float, float, float, float],
    spatial_shape: Tuple[int, int],
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Convert T days of fire observations into a model input tensor.

    Args:
        fire_history: List of T daily fire-point lists, ordered oldest→newest.
                      Each entry is a list of fire observation dicts.
        bbox:         Region bounding box (west, south, east, north).
        spatial_shape:(n_rows, n_cols) matching the training grid.
        seq_len:      Expected number of time steps (T).
        device:       Target torch device.

    Returns:
        Tensor of shape [1, T, 1, H, W], float32, on device.

    Raises:
        ValueError: if len(fire_history) != seq_len.
    """
    if len(fire_history) != seq_len:
        raise ValueError(
            f"fire_history has {len(fire_history)} days, need exactly {seq_len}"
        )

    frames = []
    for day_fires in fire_history:
        grid = _rasterize_fires_to_grid(day_fires, bbox, spatial_shape)
        frames.append(grid)  # each: (H, W)

    # Stack to (T, H, W), add batch+channel dims → (1, T, 1, H, W)
    arr = np.stack(frames, axis=0)           # (T, H, W)
    tensor = torch.from_numpy(arr)           # (T, H, W)
    tensor = tensor.unsqueeze(1)             # (T, 1, H, W)
    tensor = tensor.unsqueeze(0)             # (1, T, 1, H, W)
    return tensor.to(device)


# ---------------------------------------------------------------------------
# Output conversion — probability grid → PredictedSpreadZone list
# ---------------------------------------------------------------------------

def _cell_center(
    row: int,
    col: int,
    bbox: Tuple[float, float, float, float],
    spatial_shape: Tuple[int, int],
) -> Tuple[float, float]:
    """Return (lat, lng) of the centre of grid cell (row, col)."""
    west, south, east, north = bbox
    n_rows, n_cols = spatial_shape
    lat_span = north - south
    lng_span = east - west

    cell_h = lat_span / n_rows
    cell_w = lng_span / n_cols

    lat = north - (row + 0.5) * cell_h
    lng = west + (col + 0.5) * cell_w
    return lat, lng


def _cell_radius_km(
    bbox: Tuple[float, float, float, float],
    spatial_shape: Tuple[int, int],
) -> float:
    """
    Approximate radius (km) that represents one grid cell as a circle.

    Uses the diagonal of a single cell at the region centre latitude.
    """
    west, south, east, north = bbox
    n_rows, n_cols = spatial_shape

    center_lat = (north + south) / 2.0
    lat_deg_per_km = 1.0 / 111.0
    lng_deg_per_km = 1.0 / (111.0 * math.cos(math.radians(center_lat)))

    cell_lat_deg = (north - south) / n_rows
    cell_lng_deg = (east - west) / n_cols

    cell_h_km = cell_lat_deg / lat_deg_per_km
    cell_w_km = cell_lng_deg / lng_deg_per_km

    # Radius = half-diagonal
    return math.sqrt(cell_h_km ** 2 + cell_w_km ** 2) / 2.0


def prob_grid_to_spread_zones(
    prob_grid: np.ndarray,
    threshold: float,
    bbox: Tuple[float, float, float, float],
    spatial_shape: Tuple[int, int],
    region: str,
    arch: str,
) -> List[Dict[str, Any]]:
    """
    Convert a probability grid [H, W] to a list of PredictedSpreadZone dicts.

    Only cells where probability >= threshold are included (binary fire
    prediction, consistent with Stage 5 primary evaluation).

    Each zone retains the continuous probability value so the frontend
    can encode intensity while the binary threshold drives inclusion.

    Args:
        prob_grid:     numpy float32 array of shape (H, W), values in [0, 1].
        threshold:     VAL-derived frozen threshold for this arch/region.
        bbox:          (west, south, east, north)
        spatial_shape: (n_rows, n_cols)
        region:        Region name (used in zone IDs).
        arch:          Architecture name (used in zone IDs).

    Returns:
        List of dicts matching the PredictedSpreadZone Pydantic schema:
          id, lat, lng, radiusKm, probability
    """
    n_rows, n_cols = spatial_shape
    radius_km = _cell_radius_km(bbox, spatial_shape)
    arch_short = arch.replace("ConvLSTM", "cl").replace("Attention", "att_").replace("_L3", "L3").replace("_L5", "L5")

    zones: List[Dict[str, Any]] = []
    predicted_mask = prob_grid >= threshold  # boolean (H, W)
    fire_rows, fire_cols = np.where(predicted_mask)

    for i, (r, c) in enumerate(zip(fire_rows.tolist(), fire_cols.tolist())):
        lat, lng = _cell_center(r, c, bbox, spatial_shape)
        prob = float(prob_grid[r, c])
        zones.append({
            "id": f"ml_{arch_short}_{region}_{r}_{c}",
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "radiusKm": round(radius_km, 3),
            "probability": round(prob, 4),
        })

    logger.info(
        "prob_grid_to_spread_zones: %d cells above threshold %.4f for %s/%s",
        len(zones), threshold, arch, region,
    )
    return zones


# ---------------------------------------------------------------------------
# Main public interface
# ---------------------------------------------------------------------------

def predict_spread(
    fire_history: List[List[Dict[str, Any]]],
    arch: Optional[str] = None,
    region: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Run fire-spread prediction using Stage 5 fine-tuned checkpoints.

    Args:
        fire_history: List of daily fire-point lists, oldest→newest.
                      Each entry is a list of fire observation dicts with
                      'lat'/'lng' (API format) or 'latitude'/'longitude'
                      (FIRMS raw format) keys.
                      Length must equal the required seq_len for the arch.
        arch:         Architecture key (default: MODEL_ARCH env var or
                      "AttentionConvLSTM_L3").
        region:       Pilot region name (default: auto-selected from fire
                      locations in the MOST RECENT day of fire_history).

    Returns:
        List of PredictedSpreadZone dicts, or empty list if no cells predicted.

    Raises:
        InsufficientHistoryError: if fire_history is too short for the model.
        PredictorError:           for checkpoint/model errors.
    """
    if arch is None:
        arch = _DEFAULT_ARCH

    seq_len = _SEQ_LEN_FOR_ARCH.get(arch, 3)

    # --- Region auto-selection from most recent day's fires -----------------
    if region is None:
        most_recent_fires = fire_history[-1] if fire_history else []
        region = select_region(most_recent_fires)

    # --- Validate sequence length -------------------------------------------
    if len(fire_history) < seq_len:
        raise InsufficientHistoryError(
            f"arch={arch!r} requires seq_len={seq_len} days of fire history, "
            f"but only {len(fire_history)} days available"
        )

    # Use only the most recent seq_len days
    history_slice = fire_history[-seq_len:]

    region_info = REGION_REGISTRY[region]
    bbox = region_info["bbox"]
    spatial_shape = tuple(region_info["spatial_shape"])

    # --- Load model ---------------------------------------------------------
    device = _get_device()
    model = load_model(arch, region)

    # --- Build input tensor -------------------------------------------------
    x = build_input_tensor(
        fire_history=history_slice,
        bbox=bbox,
        spatial_shape=spatial_shape,
        seq_len=seq_len,
        device=device,
    )

    # --- Inference ----------------------------------------------------------
    model.eval()
    with torch.no_grad():
        logits = model(x)                        # [1, 1, H, W]
        probs = torch.sigmoid(logits)            # [1, 1, H, W]
        prob_grid = probs[0, 0].cpu().numpy()    # (H, W) float32

    # --- Apply frozen VAL threshold -----------------------------------------
    threshold = _get_primary_threshold(arch, region)

    # --- Convert to zones ---------------------------------------------------
    zones = prob_grid_to_spread_zones(
        prob_grid=prob_grid,
        threshold=threshold,
        bbox=bbox,
        spatial_shape=spatial_shape,
        region=region,
        arch=arch,
    )

    return zones


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class InsufficientHistoryError(Exception):
    """Raised when fewer than seq_len days of fire history are available."""


class PredictorError(Exception):
    """Raised for checkpoint / model loading failures."""
