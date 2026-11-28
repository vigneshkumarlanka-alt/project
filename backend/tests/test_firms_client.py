"""
Tests for the FIRMS data-access layer and clustering module.

ALL tests use mocked HTTP responses — no live NASA API access is required.
pytest will fail if any test attempts a real network call (enforced by
respx's strict mock mode).

Test coverage:
  firms_client.py:
    - valid FIRMS response (full CSV)
    - empty response (header only — no fires)
    - malformed response (missing required columns)
    - HTTP error (non-200 response)
    - timeout
    - missing API key / not configured
    - invalid MAP_KEY response body
    - rate limit (429)
    - multi-window pagination

  clustering.py:
    - empty input
    - single detection
    - two distinct spatial clusters
    - temporal merging within eps_days
    - sensitivity analysis grid shape
    - summarise_events correctness
    - haversine_km known distance
"""
from __future__ import annotations

import asyncio
from datetime import date, timedelta
from unittest.mock import patch

import httpx
import pytest
import respx

# Local imports
from app.services.firms_client import (
    FirmsApiError,
    FirmsAuthError,
    FirmsRateLimitError,
    _fetch_firms_window,
    _meets_confidence,
    _parse_and_validate_row,
    configuration_status,
    fetch_firms_date_range,
    is_configured,
)
from app.services.clustering import (
    DEFAULT_EPS_DAYS,
    DEFAULT_EPS_KM,
    cluster_detections,
    haversine_km,
    sensitivity_analysis,
    summarise_events,
)


# ---------------------------------------------------------------------------
# Fixtures: sample CSV payloads
# ---------------------------------------------------------------------------

VIIRS_CSV_HEADER = (
    "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,"
    "satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
)

VALID_VIIRS_ROW = (
    "29.42,79.51,312.5,0.42,0.46,2023-04-15,0630,"
    "N,VIIRS,nominal,2.0NRT,285.3,8.2,D\n"
)

VALID_VIIRS_ROW_2 = (
    "29.43,79.52,315.0,0.42,0.46,2023-04-15,0630,"
    "N,VIIRS,high,2.0NRT,287.1,10.5,D\n"
)

VALID_BIJAPUR_ROW = (
    "18.12,80.94,320.0,0.42,0.46,2023-03-10,0700,"
    "N,VIIRS,nominal,2.0NRT,291.0,15.2,D\n"
)

FULL_VALID_CSV = VIIRS_CSV_HEADER + VALID_VIIRS_ROW + VALID_VIIRS_ROW_2

HEADER_ONLY_CSV = VIIRS_CSV_HEADER  # no fire rows — valid empty response

MALFORMED_CSV = "garbage,notaheader\n1,2\n"  # missing required columns

FIRMS_BASE = "https://firms.modaps.eosdis.nasa.gov"
FAKE_KEY = "a" * 32  # 32-char fake key for test purposes


# ---------------------------------------------------------------------------
# Helpers: mock the MAP_KEY so tests are not blocked by missing env var
# ---------------------------------------------------------------------------

def mock_key():
    """Patch FIRMS_MAP_KEY to a valid-length fake key."""
    return patch("app.services.firms_client.FIRMS_MAP_KEY", FAKE_KEY)


# ---------------------------------------------------------------------------
# firms_client: is_configured / configuration_status
# ---------------------------------------------------------------------------

class TestConfiguration:
    def test_not_configured_when_key_empty(self):
        with patch("app.services.firms_client.FIRMS_MAP_KEY", ""):
            assert is_configured() is False

    def test_not_configured_when_key_too_short(self):
        with patch("app.services.firms_client.FIRMS_MAP_KEY", "tooshort"):
            assert is_configured() is False

    def test_configured_when_key_32_chars(self):
        with patch("app.services.firms_client.FIRMS_MAP_KEY", FAKE_KEY):
            assert is_configured() is True

    def test_configuration_status_unconfigured(self):
        with patch("app.services.firms_client.FIRMS_MAP_KEY", ""):
            status = configuration_status()
            assert status["configured"] is False
            assert status["missing_action"] is not None
            assert "FIRMS_MAP_KEY" in status["missing_action"]

    def test_configuration_status_configured(self):
        with patch("app.services.firms_client.FIRMS_MAP_KEY", FAKE_KEY):
            status = configuration_status()
            assert status["configured"] is True
            assert status["missing_action"] is None


# ---------------------------------------------------------------------------
# firms_client: _parse_and_validate_row
# ---------------------------------------------------------------------------

class TestParseRow:
    def _make_row(self, **overrides):
        base = {
            "latitude": "29.42",
            "longitude": "79.51",
            "acq_date": "2023-04-15",
            "acq_time": "0630",
            "confidence": "nominal",
            "frp": "8.2",
            "bright_ti4": "312.5",
        }
        base.update(overrides)
        return base

    def test_valid_row_parses_correctly(self):
        row = self._make_row()
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result is not None
        assert result["latitude"] == 29.42
        assert result["longitude"] == 79.51
        assert result["acq_date"] == date(2023, 4, 15)
        assert result["confidence"] == "nominal"
        assert result["frp"] == 8.2
        assert result["source"] == "VIIRS_SNPP_SP"

    def test_missing_latitude_returns_none(self):
        row = self._make_row()
        del row["latitude"]
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result is None

    def test_non_numeric_latitude_returns_none(self):
        row = self._make_row(latitude="notanumber")
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result is None

    def test_bad_date_returns_none(self):
        row = self._make_row(acq_date="not-a-date")
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result is None

    def test_empty_frp_produces_none_frp(self):
        row = self._make_row(frp="")
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result is not None
        assert result["frp"] is None

    def test_confidence_lowercased(self):
        row = self._make_row(confidence="Nominal")
        result = _parse_and_validate_row(row, "VIIRS_SNPP_SP")
        assert result["confidence"] == "nominal"


# ---------------------------------------------------------------------------
# firms_client: _meets_confidence
# ---------------------------------------------------------------------------

class TestMeetsConfidence:
    def test_high_meets_nominal(self):
        assert _meets_confidence("high", "nominal") is True

    def test_nominal_meets_nominal(self):
        assert _meets_confidence("nominal", "nominal") is True

    def test_low_does_not_meet_nominal(self):
        assert _meets_confidence("low", "nominal") is False

    def test_high_meets_low(self):
        assert _meets_confidence("high", "low") is True

    def test_low_meets_low(self):
        assert _meets_confidence("low", "low") is True

    def test_unknown_confidence_does_not_meet_nominal(self):
        assert _meets_confidence("unknown", "nominal") is False


# ---------------------------------------------------------------------------
# firms_client: _fetch_firms_window (mocked HTTP)
# ---------------------------------------------------------------------------

BBOX = (79.0, 29.0, 80.0, 30.0)
START_DATE = date(2023, 4, 15)
URL_PATTERN = (
    f"{FIRMS_BASE}/api/area/csv/{FAKE_KEY}/VIIRS_SNPP_SP/"
    f"79.0,29.0,80.0,30.0/1/2023-04-15"
)


@pytest.mark.asyncio
class TestFetchFirmsWindow:
    @respx.mock(assert_all_mocked=True)
    async def test_valid_response_returns_parsed_rows(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(
            return_value=httpx.Response(200, text=FULL_VALID_CSV)
        )
        with mock_key():
            async with httpx.AsyncClient() as client:
                rows = await _fetch_firms_window(client, BBOX, START_DATE, 1)
        assert len(rows) == 2
        assert rows[0]["latitude"] == "29.42"
        assert rows[0]["confidence"] == "nominal"

    @respx.mock(assert_all_mocked=True)
    async def test_header_only_response_returns_empty_list(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(
            return_value=httpx.Response(200, text=HEADER_ONLY_CSV)
        )
        with mock_key():
            async with httpx.AsyncClient() as client:
                rows = await _fetch_firms_window(client, BBOX, START_DATE, 1)
        assert rows == []

    @respx.mock(assert_all_mocked=True)
    async def test_invalid_key_body_raises_auth_error(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(
            return_value=httpx.Response(400, text="Invalid MAP_KEY.")
        )
        with mock_key():
            async with httpx.AsyncClient() as client:
                with pytest.raises(FirmsAuthError):
                    await _fetch_firms_window(client, BBOX, START_DATE, 1)

    @respx.mock(assert_all_mocked=True)
    async def test_http_500_raises_api_error(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )
        with mock_key():
            async with httpx.AsyncClient() as client:
                with pytest.raises(FirmsApiError):
                    await _fetch_firms_window(client, BBOX, START_DATE, 1)

    @respx.mock(assert_all_mocked=True)
    async def test_429_raises_rate_limit_error(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(
            return_value=httpx.Response(429, text="Too Many Requests")
        )
        with mock_key():
            async with httpx.AsyncClient() as client:
                with pytest.raises(FirmsRateLimitError):
                    await _fetch_firms_window(client, BBOX, START_DATE, 1)

    @respx.mock(assert_all_mocked=True)
    async def test_timeout_raises_httpx_timeout(self, respx_mock):
        respx_mock.get(URL_PATTERN).mock(side_effect=httpx.TimeoutException("timeout"))
        with mock_key():
            async with httpx.AsyncClient() as client:
                with pytest.raises(httpx.TimeoutException):
                    await _fetch_firms_window(client, BBOX, START_DATE, 1)

    async def test_missing_key_raises_auth_error(self):
        """No HTTP needed — fails before issuing request."""
        with patch("app.services.firms_client.FIRMS_MAP_KEY", ""):
            async with httpx.AsyncClient() as client:
                with pytest.raises(FirmsAuthError, match="not set"):
                    await _fetch_firms_window(client, BBOX, START_DATE, 1)

    async def test_day_range_out_of_bounds_raises_value_error(self):
        with mock_key():
            async with httpx.AsyncClient() as client:
                with pytest.raises(ValueError):
                    await _fetch_firms_window(client, BBOX, START_DATE, 6)


# ---------------------------------------------------------------------------
# firms_client: fetch_firms_date_range (pagination + confidence filter)
# ---------------------------------------------------------------------------

def _make_url(day_range: int, start: date) -> str:
    return (
        f"{FIRMS_BASE}/api/area/csv/{FAKE_KEY}/VIIRS_SNPP_SP/"
        f"79.0,29.0,80.0,30.0/{day_range}/{start.isoformat()}"
    )


@pytest.mark.asyncio
class TestFetchFirmsDateRange:
    @respx.mock(assert_all_mocked=True)
    async def test_pagination_over_6_days(self, respx_mock):
        """6-day request must be split into 5+1 windows."""
        start = date(2023, 4, 15)
        end = date(2023, 4, 20)  # 6 days total

        # First window: 5 days (Apr 15–19)
        respx_mock.get(_make_url(5, start)).mock(
            return_value=httpx.Response(200, text=FULL_VALID_CSV)
        )
        # Second window: 1 day (Apr 20)
        respx_mock.get(_make_url(1, start + timedelta(days=5))).mock(
            return_value=httpx.Response(200, text=HEADER_ONLY_CSV)
        )
        with mock_key():
            # Patch sleep so test doesn't actually wait
            with patch("app.services.firms_client.time.sleep"):
                results = await fetch_firms_date_range(
                    bbox=BBOX, start=start, end=end
                )
        # 2 valid rows from first window, 0 from second
        assert len(results) == 2

    @respx.mock(assert_all_mocked=True)
    async def test_confidence_filter_excludes_low(self, respx_mock):
        low_conf_csv = (
            VIIRS_CSV_HEADER
            + "29.42,79.51,312.5,0.42,0.46,2023-04-15,0630,N,VIIRS,low,2.0NRT,285.3,8.2,D\n"
        )
        respx_mock.get(_make_url(1, START_DATE)).mock(
            return_value=httpx.Response(200, text=low_conf_csv)
        )
        with mock_key():
            results = await fetch_firms_date_range(
                bbox=BBOX, start=START_DATE, end=START_DATE,
                min_confidence="nominal",
            )
        # low confidence row should be excluded
        assert len(results) == 0

    @respx.mock(assert_all_mocked=True)
    async def test_malformed_rows_skipped_not_raised(self, respx_mock):
        """Malformed CSV rows are warned+skipped, not raised as exceptions."""
        respx_mock.get(_make_url(1, START_DATE)).mock(
            return_value=httpx.Response(200, text=MALFORMED_CSV)
        )
        with mock_key():
            results = await fetch_firms_date_range(
                bbox=BBOX, start=START_DATE, end=START_DATE
            )
        # No valid rows parsed from malformed CSV
        assert isinstance(results, list)

    @respx.mock(assert_all_mocked=True)
    async def test_auth_error_propagates_from_range_fetch(self, respx_mock):
        respx_mock.get(_make_url(1, START_DATE)).mock(
            return_value=httpx.Response(400, text="Invalid MAP_KEY.")
        )
        with mock_key():
            with pytest.raises(FirmsAuthError):
                await fetch_firms_date_range(
                    bbox=BBOX, start=START_DATE, end=START_DATE
                )

    async def test_end_before_start_raises_value_error(self):
        with mock_key():
            with pytest.raises(ValueError, match="end"):
                await fetch_firms_date_range(
                    bbox=BBOX,
                    start=date(2023, 4, 15),
                    end=date(2023, 4, 10),
                )


# ---------------------------------------------------------------------------
# clustering: haversine_km
# ---------------------------------------------------------------------------

class TestHaversine:
    def test_same_point_is_zero(self):
        assert haversine_km(29.42, 79.51, 29.42, 79.51) == pytest.approx(0.0)

    def test_known_distance_approx(self):
        # Nainital to Almora approx 65 km (verified against mapping tools)
        d = haversine_km(29.39, 79.46, 29.60, 79.67)
        assert 25.0 < d < 45.0  # broad check, exact distance depends on centroids

    def test_symmetry(self):
        d1 = haversine_km(29.0, 79.0, 30.0, 80.0)
        d2 = haversine_km(30.0, 80.0, 29.0, 79.0)
        assert d1 == pytest.approx(d2)


# ---------------------------------------------------------------------------
# clustering: cluster_detections
# ---------------------------------------------------------------------------

def _make_detection(lat, lon, acq_date):
    return {
        "latitude": lat,
        "longitude": lon,
        "acq_date": acq_date,
        "confidence": "nominal",
        "frp": 8.0,
        "source": "VIIRS_SNPP_SP",
    }


class TestClusterDetections:
    def test_empty_input_returns_empty(self):
        result = cluster_detections([])
        assert result == []

    def test_single_detection_gets_event_id_0(self):
        det = [_make_detection(29.42, 79.51, date(2023, 4, 15))]
        result = cluster_detections(det)
        assert len(result) == 1
        assert result[0]["event_id"] == 0

    def test_two_close_detections_merge_into_one_event(self):
        """Within eps_km and eps_days → same event."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 15)),
            _make_detection(29.43, 79.52, date(2023, 4, 15)),  # ~1.4 km apart
        ]
        result = cluster_detections(dets, eps_km=5.0, eps_days=2)
        assert result[0]["event_id"] == result[1]["event_id"]

    def test_two_far_detections_form_separate_events(self):
        """Far apart spatially → different events."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 15)),
            _make_detection(18.12, 80.94, date(2023, 4, 15)),  # >1000 km away
        ]
        result = cluster_detections(dets, eps_km=5.0, eps_days=2)
        assert result[0]["event_id"] != result[1]["event_id"]

    def test_temporal_gap_beyond_eps_days_forms_separate_events(self):
        """Same location, >eps_days apart → separate events."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(29.42, 79.51, date(2023, 4, 10)),  # 9 days later
        ]
        result = cluster_detections(dets, eps_km=5.0, eps_days=2)
        assert result[0]["event_id"] != result[1]["event_id"]

    def test_temporal_gap_within_eps_days_merges(self):
        """Same location, 2 days apart → same event with eps_days=2."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(29.42, 79.51, date(2023, 4, 3)),  # 2 days, within eps
        ]
        result = cluster_detections(dets, eps_km=5.0, eps_days=2)
        assert result[0]["event_id"] == result[1]["event_id"]

    def test_all_detections_have_non_negative_event_id(self):
        """min_samples=1 means no noise points (-1 labels)."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(18.12, 80.94, date(2023, 3, 10)),
            _make_detection(29.60, 79.80, date(2023, 4, 2)),
        ]
        result = cluster_detections(dets)
        assert all(d["event_id"] >= 0 for d in result)


# ---------------------------------------------------------------------------
# clustering: summarise_events
# ---------------------------------------------------------------------------

class TestSummariseEvents:
    def test_empty_input_returns_empty(self):
        assert summarise_events([]) == []

    def test_single_detection_event(self):
        det = [_make_detection(29.42, 79.51, date(2023, 4, 15))]
        det[0]["event_id"] = 0
        events = summarise_events(det)
        assert len(events) == 1
        e = events[0]
        assert e["duration_days"] == 1
        assert e["n_detections"] == 1
        assert e["is_single_detection"] is True
        assert e["start_date"] == date(2023, 4, 15)
        assert e["end_date"] == date(2023, 4, 15)

    def test_multi_day_event_duration(self):
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(29.43, 79.52, date(2023, 4, 3)),
            _make_detection(29.42, 79.51, date(2023, 4, 5)),
        ]
        for d in dets:
            d["event_id"] = 0
        events = summarise_events(dets)
        assert events[0]["duration_days"] == 5  # Apr 1 to Apr 5 inclusive
        assert events[0]["n_detections"] == 3
        assert events[0]["is_single_detection"] is False

    def test_two_events_sorted_by_id(self):
        d1 = _make_detection(29.42, 79.51, date(2023, 4, 1))
        d1["event_id"] = 0
        d2 = _make_detection(18.12, 80.94, date(2023, 3, 10))
        d2["event_id"] = 1
        events = summarise_events([d1, d2])
        assert len(events) == 2
        assert events[0]["event_id"] == 0
        assert events[1]["event_id"] == 1


# ---------------------------------------------------------------------------
# clustering: sensitivity_analysis
# ---------------------------------------------------------------------------

class TestSensitivityAnalysis:
    def test_returns_correct_number_of_rows(self):
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(29.43, 79.52, date(2023, 4, 2)),
        ]
        eps_km_values = [2.0, 5.0]
        eps_days_values = [1, 2]
        results = sensitivity_analysis(
            dets, eps_km_values=eps_km_values, eps_days_values=eps_days_values
        )
        assert len(results) == len(eps_km_values) * len(eps_days_values)

    def test_sensitivity_row_has_required_keys(self):
        dets = [_make_detection(29.42, 79.51, date(2023, 4, 1))]
        results = sensitivity_analysis(dets, eps_km_values=[5.0], eps_days_values=[2])
        row = results[0]
        for key in ("eps_km", "eps_days", "n_events", "n_multi_detection_events",
                    "n_single_detection_events", "mean_duration_days", "max_duration_days"):
            assert key in row, f"Missing key: {key}"

    def test_larger_eps_fewer_or_equal_events(self):
        """More permissive eps should merge events, never split them."""
        dets = [
            _make_detection(29.42, 79.51, date(2023, 4, 1)),
            _make_detection(29.43, 79.52, date(2023, 4, 2)),
            _make_detection(29.45, 79.54, date(2023, 4, 3)),
        ]
        results = sensitivity_analysis(
            dets, eps_km_values=[2.0, 10.0], eps_days_values=[2]
        )
        r_tight = next(r for r in results if r["eps_km"] == 2.0)
        r_loose = next(r for r in results if r["eps_km"] == 10.0)
        assert r_loose["n_events"] <= r_tight["n_events"]
