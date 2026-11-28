"""
Feature provider interfaces for FireSight AI — Phase 3A.

PURPOSE
-------
This module defines a clean, typed interface (FeatureProvider protocol) for
all input feature layers that a spatiotemporal fire-spread model can consume.

Phase 3A implements only the FIRMS observation provider (binary fire mask).
All other environmental features (ERA5 weather, NDVI, SRTM elevation) are
defined as stub providers that raise NotImplementedError with clear messages.

DESIGN RATIONALE
----------------
Using a Protocol (structural subtyping) rather than an ABC means:
- Providers can be added without modifying base classes.
- Future providers (e.g. ERA5Provider) just implement the protocol's three
  attributes and one method, then plug in with no changes elsewhere.
- Type checkers (mypy/pyright) will catch missing implementations at
  development time rather than runtime.

ADDING A NEW FEATURE PROVIDER (future)
---------------------------------------
1. Create a new class implementing FeatureProvider (below).
2. Set feature_name, feature_shape, and feature_dtype as class attributes.
3. Implement get(region, acq_date, grid) → np.ndarray of shape `feature_shape`.
4. Register it in FeatureRegistry (bottom of this file).
5. The builder will automatically include it in dataset construction.

DO NOT:
- Return numpy arrays of zeros as a silent approximation for missing data.
  Raise NotImplementedError or a custom FeatureNotAvailableError instead.
- Fabricate plausible-looking values (e.g. typical temperature for the season).
- Mark a stub as "implemented" before actual data integration.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, ClassVar

import numpy as np

from app.services.dataset.grid import RegionGrid

logger = logging.getLogger("firesight.dataset.features")


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class FeatureNotAvailableError(Exception):
    """
    Raised when a feature provider cannot supply data for the requested
    region/date combination — e.g. because external data has not been
    downloaded or integrated yet.

    Callers should catch this and decide whether to skip the sequence,
    fill with a sentinel value, or abort the build.
    """


# ---------------------------------------------------------------------------
# FeatureProvider protocol
# ---------------------------------------------------------------------------

class FeatureProvider:
    """
    Abstract interface for all input feature layers.

    Subclasses MUST set the class-level attributes and override `get`.

    Attributes
    ----------
    feature_name  : str
        Short machine-readable name (e.g. "firms_fire_mask", "era5_t2m").
    feature_shape : tuple[int, ...]
        Shape of the returned array relative to the grid. For scalar-per-cell
        features this is () (empty tuple, meaning one value per cell).
        The builder will stack these to produce (C, H, W) feature tensors.
    feature_dtype : np.dtype
        NumPy dtype of the returned values (e.g. np.uint8, np.float32).
    description   : str
        Human-readable description for the feature schema JSON.
    source        : str
        Data origin (e.g. "NASA FIRMS VIIRS_SNPP_SP", "ERA5", "SRTM v3").
    phase_available : str
        Phase in which this provider is implemented ("3A", "3B", "future").
    """
    feature_name: ClassVar[str] = ""
    feature_shape: ClassVar[tuple] = ()
    feature_dtype: ClassVar[Any] = np.float32
    description: ClassVar[str] = ""
    source: ClassVar[str] = ""
    phase_available: ClassVar[str] = "future"

    def get(
        self,
        region: str,
        acq_date: date,
        grid: RegionGrid,
    ) -> np.ndarray:
        """
        Return the feature array for one (region, date) pair.

        Returns
        -------
        np.ndarray of shape (H, W) (one scalar per cell) or (C, H, W)
        for multi-channel features. dtype = self.feature_dtype.

        Raises
        ------
        FeatureNotAvailableError if data is not available.
        NotImplementedError if the subclass has not implemented this method.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.get() is not implemented. "
            f"Feature '{self.feature_name}' is a placeholder for Phase {self.phase_available}. "
            f"Do not call this provider until integration is complete."
        )

    def to_schema_dict(self) -> dict:
        """Return a JSON-serialisable schema entry for this feature."""
        return {
            "feature_name": self.feature_name,
            "description": self.description,
            "source": self.source,
            "shape_per_cell": list(self.feature_shape),
            "dtype": str(self.feature_dtype),
            "phase_available": self.phase_available,
            "implemented": self.phase_available == "3A",
        }


# ---------------------------------------------------------------------------
# Phase 3A — Implemented providers
# ---------------------------------------------------------------------------

class FIRMSFireMaskProvider(FeatureProvider):
    """
    Binary fire observation mask derived from FIRMS VIIRS S-NPP SP detections.

    Value 1 in cell (row, col) on a given day indicates ≥1 FIRMS detection
    was rasterized into that cell.

    Phase 3A limitation: rasters are built from Phase 2 event centroids,
    not raw per-detection positions (centroid approximation — see sequences.py).

    SATELLITE DETECTION LIMITATIONS:
    - Cloud cover can suppress detection even when fires are burning.
    - Satellite overpass timing (~2 passes/day for VIIRS) means some fires
      are only detected in part of each day's data.
    - VIIRS 375-m pixels are merged to 0.01° (≈1.1 km) grid cells; sub-cell
      spatial detail is lost.
    - Confidence filtering (nominal+high only) excludes low-confidence
      detections that may represent real fires.
    This raster is a PROXY TARGET, not ground-truth fire presence/absence.
    """
    feature_name = "firms_fire_mask"
    feature_shape = ()   # scalar per cell: (H, W) → one value per cell
    feature_dtype = np.uint8
    description = (
        "Binary fire observation mask from FIRMS VIIRS S-NPP Standard Processing. "
        "1 = ≥1 detection in this cell on this day (centroid approximation in Phase 3A). "
        "0 = no detection. NOT ground-truth fire presence."
    )
    source = "NASA FIRMS VIIRS_SNPP_SP (2021–2023)"
    phase_available = "3A"

    def get(
        self,
        region: str,
        acq_date: date,
        grid: RegionGrid,
        raster: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Return a pre-built binary raster.

        This provider does not fetch data live — the raster must be
        pre-computed by build_daily_rasters() and passed in.
        """
        if raster is None:
            raise FeatureNotAvailableError(
                f"No pre-built raster provided for region={region} date={acq_date}. "
                "Call build_daily_rasters() before using FIRMSFireMaskProvider."
            )
        return raster.astype(np.uint8)


# ---------------------------------------------------------------------------
# Phase 3B / future — Stub providers
# ---------------------------------------------------------------------------

class ERA5TemperatureProvider(FeatureProvider):
    """
    ERA5 2-metre air temperature (K → °C conversion recommended for ML).

    Data source: Copernicus Climate Change Service ERA5 hourly data on single
    levels, aggregated to daily mean. Resolution: 0.25° (≈28 km) — requires
    bilinear interpolation to 0.01° target grid.

    NOT YET IMPLEMENTED — Phase 3B.
    """
    feature_name = "era5_t2m"
    feature_shape = ()
    feature_dtype = np.float32
    description = "ERA5 daily mean 2-metre temperature (K). Not yet integrated."
    source = "Copernicus ERA5 (CDS API)"
    phase_available = "3B"


class ERA5RelativeHumidityProvider(FeatureProvider):
    """
    ERA5 relative humidity at 1000 hPa (%).

    Alternative: dewpoint depression (T2m - Td) is often more informative
    for fire danger than raw RH. Methodological choice deferred to Phase 3B.

    NOT YET IMPLEMENTED — Phase 3B.
    """
    feature_name = "era5_rh1000"
    feature_shape = ()
    feature_dtype = np.float32
    description = (
        "ERA5 daily mean relative humidity at 1000 hPa (%). "
        "Note: dewpoint depression may be more informative. Decision deferred to Phase 3B."
    )
    source = "Copernicus ERA5 (CDS API)"
    phase_available = "3B"


class ERA5WindSpeedProvider(FeatureProvider):
    """
    ERA5 10-metre wind speed magnitude (m/s).

    Derived from u10 and v10 components: speed = sqrt(u10² + v10²).
    NOT YET IMPLEMENTED — Phase 3B.
    """
    feature_name = "era5_wind_speed_10m"
    feature_shape = ()
    feature_dtype = np.float32
    description = "ERA5 daily mean 10-m wind speed magnitude (m/s). Not yet integrated."
    source = "Copernicus ERA5 (CDS API)"
    phase_available = "3B"


class ERA5WindDirectionProvider(FeatureProvider):
    """
    ERA5 10-metre wind direction (degrees from north, clockwise).

    Encoding choice: sin/cos encoding recommended over raw degrees to avoid
    the 0°/360° discontinuity. Decision deferred to Phase 3B.
    NOT YET IMPLEMENTED — Phase 3B.

    OPEN QUESTION: Should this be encoded as (sin, cos) producing a 2-channel
    feature, or as raw degrees? Documenting the ambiguity here rather than
    silently choosing.
    """
    feature_name = "era5_wind_dir_10m"
    feature_shape = ()  # May become (2,) for sin/cos encoding
    feature_dtype = np.float32
    description = (
        "ERA5 daily mean 10-m wind direction (degrees). "
        "Encoding (raw vs sin/cos) is an open methodological question — see docstring."
    )
    source = "Copernicus ERA5 (CDS API)"
    phase_available = "3B"


class NDVIProvider(FeatureProvider):
    """
    MODIS NDVI (Normalized Difference Vegetation Index) — vegetation fuel proxy.

    Source: MODIS MOD13A2 (Terra) or MYD13A2 (Aqua) 16-day 1-km composite.
    Temporal interpolation needed to get daily estimates.
    NOT YET IMPLEMENTED — future.
    """
    feature_name = "modis_ndvi"
    feature_shape = ()
    feature_dtype = np.float32
    description = "MODIS 16-day NDVI composite (MOD13A2), interpolated to daily. Not yet integrated."
    source = "NASA MODIS MOD13A2 via AppEEARS or direct HDF download"
    phase_available = "future"


class SRTMElevationProvider(FeatureProvider):
    """
    SRTM v3 1-arc-second (~30 m) terrain elevation (metres above sea level).

    This is a static feature — same value for every date. Must be downsampled
    from 30 m to 0.01° (≈1.1 km) grid using bilinear or area-average resampling.
    NOT YET IMPLEMENTED — future.
    """
    feature_name = "srtm_elevation"
    feature_shape = ()
    feature_dtype = np.float32
    description = "SRTM v3 elevation (m ASL), resampled to 0.01° grid. Static feature. Not yet integrated."
    source = "NASA SRTM v3 (EarthData)"
    phase_available = "future"


# ---------------------------------------------------------------------------
# Feature registry
# ---------------------------------------------------------------------------

class FeatureRegistry:
    """
    Central registry of all known feature providers.

    Used by the builder to enumerate available features and generate the
    feature schema JSON without hard-coding feature lists elsewhere.
    """

    ALL_PROVIDERS: list[FeatureProvider] = [
        FIRMSFireMaskProvider(),
        ERA5TemperatureProvider(),
        ERA5RelativeHumidityProvider(),
        ERA5WindSpeedProvider(),
        ERA5WindDirectionProvider(),
        NDVIProvider(),
        SRTMElevationProvider(),
    ]

    @classmethod
    def implemented(cls) -> list[FeatureProvider]:
        """Return providers available in Phase 3A (implemented = True)."""
        return [p for p in cls.ALL_PROVIDERS if p.phase_available == "3A"]

    @classmethod
    def planned(cls) -> list[FeatureProvider]:
        """Return providers planned for future phases."""
        return [p for p in cls.ALL_PROVIDERS if p.phase_available != "3A"]

    @classmethod
    def to_schema_dict(cls) -> dict:
        """Full feature schema JSON for the dataset metadata."""
        return {
            "implemented_features": [p.to_schema_dict() for p in cls.implemented()],
            "planned_features": [p.to_schema_dict() for p in cls.planned()],
            "note": (
                "Planned features raise FeatureNotAvailableError (not NotImplementedError) "
                "when called, ensuring they are never silently substituted with zeros. "
                "To integrate a new feature: implement get(), set phase_available='3B' "
                "or '3A', and add integration tests."
            ),
        }
