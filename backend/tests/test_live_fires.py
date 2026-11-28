"""Tests for the NASA FIRMS live-data integration layer.

These tests verify:
  1. Mock mode is served when USE_MOCK_DATA=true (regardless of FIRMS key).
  2. Live mode calls FIRMS and maps rows into the ActiveFire schema shape.
  3. An empty FIRMS response returns an empty list (no 500).
  4. A 429 rate-limit response raises FirmsUnavailableError — no silent demo fallback.
  5. A non-200 FIRMS error raises FirmsUnavailableError — no silent demo fallback.
  6. A missing key raises FirmsUnavailableError — no silent demo fallback.

DESIGN CONTRACT (enforced by these tests):
  - In LIVE mode (USE_MOCK_DATA=false) all FIRMS errors raise FirmsUnavailableError.
  - The SCHEDULER catches FirmsUnavailableError, updates health=error, and the
    frontend displays "Live fire data unavailable." — it NEVER substitutes demo data.
  - Silent fallback to demo/sample data in LIVE mode would mislead responders,
    violating the project's scientific-integrity requirements.

The tests use ``patch`` to intercept firms_client calls so no real network
calls are made, and ``monkeypatch``/``importlib.reload`` to toggle
the USE_MOCK_DATA / FIRMS_MAP_KEY environment variables between test cases.
"""

from __future__ import annotations

import importlib
import os
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import AsyncClient, Response
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_KEY = "a" * 32  # valid-length mock MAP_KEY
UTTARAKHAND_BBOX = (79.0, 29.0, 80.0, 30.0)


def _make_raw_row(
    lat: float = 29.5,
    lng: float = 79.5,
    acq_date: str = "2024-04-15",
    acq_time: str = "1200",
    confidence: str = "high",
    frp: str = "45.3",
) -> dict:
    """Return a dict that mimics a parsed FIRMS CSV row from firms_client."""
    return {
        "latitude": lat,
        "longitude": lng,
        "acq_date": date.fromisoformat(acq_date),
        "acq_time": acq_time,
        "confidence": confidence,
        "frp": float(frp) if frp else None,
        "source": "VIIRS_SNPP_SP",
    }


# ---------------------------------------------------------------------------
# Test: mock mode
# ---------------------------------------------------------------------------

class TestMockMode:
    """fetch_active_fires returns sample_store data when USE_MOCK_DATA=true."""

    @pytest.mark.asyncio
    async def test_returns_sample_fires_in_mock_mode(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK_DATA", "true")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        # Reload the module so env vars take effect
        from app.services import external_apis
        importlib.reload(external_apis)

        from app.data import sample_store
        result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        assert isinstance(result, list)
        assert len(result) == len(sample_store.ACTIVE_FIRES)
        # Each item must have the required ActiveFire fields
        for fire in result:
            assert "id" in fire
            assert "lat" in fire
            assert "lng" in fire
            assert "confidence" in fire
            assert "detectedHoursAgo" in fire

    @pytest.mark.asyncio
    async def test_mock_mode_does_not_call_firms(self, monkeypatch):
        """No HTTP requests to FIRMS should be made in mock mode."""
        monkeypatch.setenv("USE_MOCK_DATA", "true")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis
        importlib.reload(external_apis)

        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)
            mock_get.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_key_in_live_mode_raises_unavailable(self, monkeypatch):
        """
        LIVE mode + missing key → FirmsUnavailableError.

        DESIGN INTENT: The system must NEVER silently substitute demo data
        when configured for live mode. This would mislead emergency responders
        into seeing demo fires instead of 'no data' status.
        The scheduler catches FirmsUnavailableError and marks health=error.
        """
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", "")  # empty → invalid

        from app.services import external_apis
        importlib.reload(external_apis)

        with pytest.raises(external_apis.FirmsUnavailableError, match="FIRMS_MAP_KEY"):
            await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)


# ---------------------------------------------------------------------------
# Test: live mode — successful response
# ---------------------------------------------------------------------------

class TestLiveMode:
    """fetch_active_fires maps FIRMS rows into ActiveFire schema shape."""

    @pytest.mark.asyncio
    async def test_maps_firms_rows_to_schema(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        fake_rows = [
            _make_raw_row(lat=29.42, lng=79.51, confidence="high"),
            _make_raw_row(lat=29.36, lng=79.44, confidence="nominal"),
        ]

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            return_value=fake_rows,
        ):
            result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        assert len(result) == 2
        for fire in result:
            assert "id" in fire
            assert "lat" in fire and isinstance(fire["lat"], float)
            assert "lng" in fire and isinstance(fire["lng"], float)
            assert fire["confidence"] in {"low", "nominal", "high"}
            assert isinstance(fire["detectedHoursAgo"], float)

    @pytest.mark.asyncio
    async def test_confidence_mapping(self, monkeypatch):
        """NASA confidence strings 'h'/'n'/'l' map to our schema literals."""
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        fake_rows = [
            _make_raw_row(confidence="h"),
            _make_raw_row(confidence="n"),
            _make_raw_row(confidence="high"),
            _make_raw_row(confidence="nominal"),
        ]

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            return_value=fake_rows,
        ):
            result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        confidences = [f["confidence"] for f in result]
        assert confidences == ["high", "nominal", "high", "nominal"]

    @pytest.mark.asyncio
    async def test_unique_ids_generated_for_distinct_coordinates(self, monkeypatch):
        """
        Each mapped fire at DISTINCT coordinates must have a unique ID.

        The stable ID formula uses lat+lng+date+time, so different coordinates
        produce different IDs. Identical coordinates on the same acq_time are
        deduplicated by FIRMS itself (they'd be the same detection) — our
        stable_id formula correctly reflects this: duplicate coordinates → same ID.
        This test uses distinct coordinates to verify uniqueness works correctly.
        """
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        # 5 rows with DISTINCT coordinates and times → must produce 5 unique IDs
        fake_rows = [
            _make_raw_row(lat=29.50 + i * 0.01, lng=79.50 + i * 0.01, acq_time=f"{1200 + i:04d}")
            for i in range(5)
        ]

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            return_value=fake_rows,
        ):
            result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        ids = [f["id"] for f in result]
        assert len(ids) == len(set(ids)), "IDs must be unique for distinct coordinates"

    @pytest.mark.asyncio
    async def test_identical_coordinates_produce_stable_id(self, monkeypatch):
        """
        Identical lat/lng/date/time → same stable ID (correct deduplication behavior).

        Real FIRMS NRT data never produces duplicate detections at the same coordinates
        in the same acquisition. If they do occur (multi-source overlap), the stable
        ID formula intentionally deduplicates them — this is correct behavior.
        """
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        # Same lat/lng/time → same stable ID (deduplication intent)
        fake_rows = [_make_raw_row() for _ in range(3)]

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            return_value=fake_rows,
        ):
            result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        # All three produce the same stable ID — this is the designed deduplication
        ids = [f["id"] for f in result]
        assert len(set(ids)) == 1, (
            "Identical lat/lng/acq_time rows should produce the same stable_id "
            "(FIRMS deduplication: same detection reported by multiple sub-sources)"
        )


# ---------------------------------------------------------------------------
# Test: live mode — empty response
# ---------------------------------------------------------------------------

class TestEmptyFirmsResponse:
    @pytest.mark.asyncio
    async def test_empty_firms_returns_empty_list(self, monkeypatch):
        """When FIRMS returns no detections, the endpoint returns [] not 500."""
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            return_value=[],
        ):
            result = await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

        assert result == []


# ---------------------------------------------------------------------------
# Test: live mode — error handling (NO silent fallback)
# ---------------------------------------------------------------------------

class TestFirmsErrorHandling:
    """
    FIRMS errors in LIVE mode raise FirmsUnavailableError — they do NOT
    silently fall back to mock/demo data.

    DESIGN INTENT:
      Silently serving demo fires when live FIRMS is unavailable would cause
      emergency responders to see synthetic hotspots instead of a clear
      "data unavailable" status. This is a safety-critical requirement.

      The scheduler catches FirmsUnavailableError, sets health[firms]="error",
      and the frontend displays "Live fire data unavailable." with a timestamp
      of last successful update. No fake fires are ever shown.
    """

    @pytest.mark.asyncio
    async def test_rate_limit_raises_unavailable_not_demo_fallback(self, monkeypatch):
        """429 rate-limit → raises FirmsUnavailableError. No demo data returned."""
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            side_effect=firms_client.FirmsRateLimitError("rate limit"),
        ):
            with pytest.raises(external_apis.FirmsUnavailableError, match="rate limit"):
                await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

    @pytest.mark.asyncio
    async def test_auth_error_raises_unavailable_not_demo_fallback(self, monkeypatch):
        """Bad MAP_KEY → FirmsAuthError → raises FirmsUnavailableError. No demo data."""
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            side_effect=firms_client.FirmsAuthError("invalid key"),
        ):
            with pytest.raises(external_apis.FirmsUnavailableError, match="FIRMS API error"):
                await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)

    @pytest.mark.asyncio
    async def test_api_error_raises_unavailable_not_demo_fallback(self, monkeypatch):
        """Non-200 FIRMS API error → raises FirmsUnavailableError. No demo data."""
        monkeypatch.setenv("USE_MOCK_DATA", "false")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis, firms_client
        importlib.reload(external_apis)

        with patch.object(
            firms_client,
            "fetch_firms_date_range",
            new_callable=AsyncMock,
            side_effect=firms_client.FirmsApiError("HTTP 503"),
        ):
            with pytest.raises(external_apis.FirmsUnavailableError, match="FIRMS API error"):
                await external_apis.fetch_active_fires(UTTARAKHAND_BBOX, days=1)


# ---------------------------------------------------------------------------
# Test: /api/fires endpoint integration
# ---------------------------------------------------------------------------

class TestFiresEndpoint:
    """Integration tests for the /api/fires HTTP endpoint."""

    def test_endpoint_returns_list_in_mock_mode(self, monkeypatch):
        monkeypatch.setenv("USE_MOCK_DATA", "true")
        monkeypatch.setenv("FIRMS_MAP_KEY", FAKE_KEY)

        from app.services import external_apis
        importlib.reload(external_apis)

        from app.main import app
        with TestClient(app) as client:
            response = client.get("/api/fires")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0

    def test_endpoint_schema_compliance(self, monkeypatch):
        """Each item in /api/fires must match the ActiveFire schema."""
        monkeypatch.setenv("USE_MOCK_DATA", "true")

        from app.services import external_apis
        importlib.reload(external_apis)

        from app.main import app
        with TestClient(app) as client:
            response = client.get("/api/fires")

        assert response.status_code == 200
        for fire in response.json():
            assert set(fire.keys()) >= {"id", "lat", "lng", "confidence", "detectedHoursAgo"}
            assert fire["confidence"] in {"low", "nominal", "high"}
            assert isinstance(fire["lat"], (int, float))
            assert isinstance(fire["lng"], (int, float))
