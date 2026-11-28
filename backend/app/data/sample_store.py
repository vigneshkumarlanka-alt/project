"""
SAMPLE DATA FOR BACKEND DEVELOPMENT ONLY.

Mirrors src/data/sampleData.js on the frontend exactly — same illustrative
fire locations, risk scores, and factor weights, NOT real model output.
Once Phase 3 training and the real data pipeline are done, replace the
functions in this file with real database/model queries. Every router in
app/routers/ calls into this module, so that's the only place that needs
to change to go from sample data to real data.
"""

from datetime import datetime, timezone

REGION_CENTER = (29.39, 79.46)  # Nainital district, Uttarakhand pilot region

ACTIVE_FIRES = [
    {"id": "f1", "lat": 29.42, "lng": 79.51, "confidence": "high", "detectedHoursAgo": 3},
    {"id": "f2", "lat": 29.36, "lng": 79.44, "confidence": "nominal", "detectedHoursAgo": 9},
    {"id": "f3", "lat": 29.31, "lng": 79.58, "confidence": "high", "detectedHoursAgo": 1},
]

PREDICTED_SPREAD = [
    {"id": "p1", "lat": 29.43, "lng": 79.53, "radiusKm": 2.4, "probability": 0.62},
    {"id": "p2", "lat": 29.32, "lng": 79.6, "radiusKm": 1.6, "probability": 0.41},
]

SMOKE_RISK_ZONES = [
    {"id": "s1", "lat": 29.45, "lng": 79.55, "radiusKm": 4.2, "level": "moderate"},
]

VILLAGES = [
    {
        "id": "v1", "name": "Sample Village A", "lat": 29.44, "lng": 79.52,
        "fireDistanceKm": 3.1, "smokeRisk": "high", "aqi": 168,
        "spreadRisk": "high", "dangerRating": "very-high",
        "factors": [
            {"factor": "Wind toward settlement", "weight": 0.34},
            {"factor": "Fire proximity", "weight": 0.29},
            {"factor": "Low humidity", "weight": 0.21},
            {"factor": "Vegetation dryness", "weight": 0.16},
        ],
    },
    {
        "id": "v2", "name": "Sample Village B", "lat": 29.34, "lng": 79.47,
        "fireDistanceKm": 8.4, "smokeRisk": "low", "aqi": 92,
        "spreadRisk": "moderate", "dangerRating": "moderate",
        "factors": [
            {"factor": "Fire proximity", "weight": 0.31},
            {"factor": "Terrain slope", "weight": 0.27},
            {"factor": "Wind direction (away)", "weight": -0.18},
            {"factor": "Recent rainfall", "weight": -0.24},
        ],
    },
    {
        "id": "v3", "name": "Sample Village C", "lat": 29.29, "lng": 79.61,
        "fireDistanceKm": 1.8, "smokeRisk": "moderate", "aqi": 141,
        "spreadRisk": "extreme", "dangerRating": "extreme",
        "factors": [
            {"factor": "Fire proximity", "weight": 0.42},
            {"factor": "Wind toward settlement", "weight": 0.33},
            {"factor": "Vegetation dryness", "weight": 0.19},
            {"factor": "Single-road access", "weight": 0.06},
        ],
    },
]

EVACUATION_ROUTES = [
    {
        "id": "r1", "villageId": "v3",
        "path": [[29.29, 79.61], [29.27, 79.585], [29.255, 79.55]],
    },
]

SHELTERS = [
    # ── Uttarakhand ──────────────────────────────────────────────────────────
    # REFERENCE DATA: government buildings — NOT confirmed emergency shelters.
    # capacity=None for all reference shelters: operational capacity is
    # UNVERIFIED and must never be displayed as a factual figure.
    # (Any historical capacity estimates have been removed — they were
    # unverified approximations and must not be presented as facts.)
    {"id": "sh1",  "name": "Community Hall - Bhowali",      "lat": 29.373, "lng": 79.512, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh2",  "name": "Govt. School - Ramgarh",         "lat": 29.420, "lng": 79.440, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh3",  "name": "Panchayat Bhawan - Dhari",       "lat": 29.255, "lng": 79.545, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh4",  "name": "SDM Office - Nainital",           "lat": 29.380, "lng": 79.463, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh5",  "name": "Govt. Inter College - Almora",   "lat": 29.598, "lng": 79.659, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh6",  "name": "Tehsil Bhawan - Champawat",      "lat": 29.334, "lng": 80.091, "capacity": None, "source": "reference", "availability": "unknown"},

    # ── Jammu & Kashmir ──────────────────────────────────────────────────────
    {"id": "sh10", "name": "Govt. Degree College - Kishtwar", "lat": 33.313, "lng": 75.768, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh11", "name": "District Hospital - Kishtwar",    "lat": 33.315, "lng": 75.770, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh12", "name": "SDM Complex - Dachhan",           "lat": 33.428, "lng": 75.735, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh13", "name": "Govt. School - Paddar",           "lat": 33.140, "lng": 76.100, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh14", "name": "District Hospital - Kupwara",     "lat": 34.525, "lng": 74.263, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh15", "name": "Govt. College - Handwara",        "lat": 34.398, "lng": 74.283, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh16", "name": "Block HQ - Langate",              "lat": 34.549, "lng": 74.537, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh17", "name": "Community Hall - Drugmulla",      "lat": 34.599, "lng": 74.151, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh18", "name": "Tehsil Office - Poonch",          "lat": 33.773, "lng": 74.095, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh19", "name": "Govt. HS School - Surankote",     "lat": 33.650, "lng": 74.271, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh20", "name": "District Hospital - Reasi",       "lat": 33.084, "lng": 74.830, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh21", "name": "Govt. College - Ramban",          "lat": 33.245, "lng": 75.236, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh22", "name": "SDM Office - Bhaderwah",          "lat": 33.141, "lng": 75.720, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh23", "name": "Govt. School - Inderwal",         "lat": 33.472, "lng": 75.857, "capacity": None, "source": "reference", "availability": "unknown"},

    # ── Himachal Pradesh ─────────────────────────────────────────────────────
    {"id": "sh30", "name": "SDM Office - Nahan",              "lat": 30.561, "lng": 77.296, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh31", "name": "District Hospital - Solan",       "lat": 30.908, "lng": 77.099, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh32", "name": "Govt. College - Kasauli",         "lat": 30.895, "lng": 76.963, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh33", "name": "Block Dev. Office - Kandaghat",   "lat": 30.985, "lng": 77.110, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh34", "name": "Tehsil Complex - Jogindernagar",  "lat": 31.995, "lng": 76.795, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh35", "name": "District Hospital - Mandi",       "lat": 31.709, "lng": 76.932, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh36", "name": "Govt. College - Palampur",        "lat": 32.110, "lng": 76.539, "capacity": None, "source": "reference", "availability": "unknown"},

    # ── Punjab ───────────────────────────────────────────────────────────────
    {"id": "sh40", "name": "SDM Office - Firozpur",           "lat": 30.925, "lng": 74.608, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh41", "name": "Govt. School - Mamdot",           "lat": 30.811, "lng": 74.262, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh42", "name": "Community Centre - Tarn Taran",   "lat": 31.451, "lng": 74.927, "capacity": None, "source": "reference", "availability": "unknown"},
    {"id": "sh43", "name": "District Hospital - Amritsar",    "lat": 31.634, "lng": 74.872, "capacity": None, "source": "reference", "availability": "unknown"},
]



def get_telemetry() -> dict:
    """Computed from the current sample store — will read from the real
    cache table (Section IV of the paper) once the data pipeline exists.

    Note: this computes regionAqi as the max across villages, which is a
    reasonable real-world choice but means it can differ from any hardcoded
    sample value elsewhere (e.g. the frontend's standalone sampleData.js) —
    once this API is the single source of truth, that discrepancy goes away."""
    highest = max(VILLAGES, key=lambda v: _danger_rank(v["dangerRating"]))
    return {
        "activeFireCount": len(ACTIVE_FIRES),
        "highestRiskVillage": highest["name"],
        "regionAqi": max(v["aqi"] for v in VILLAGES),
        "lastUpdated": "12 min ago",  # placeholder — real value once scheduled refresh exists
    }


def get_danger_rating(region: str = "uttarakhand-pilot") -> dict:
    """Placeholder for the FSI-aligned Fire Weather Index baseline (Table II
    of the paper). Real implementation needs weather ingestion wired up —
    see app/services/external_apis.py."""
    return {
        "region": region,
        "rating": "high",
        "computedAt": datetime.now(timezone.utc).isoformat(),
    }


def _danger_rank(rating: str) -> int:
    order = ["low", "moderate", "high", "very-high", "extreme"]
    return order.index(rating) if rating in order else 0
