// ---------------------------------------------------------------------------
// SAMPLE DATA FOR FRONTEND DEVELOPMENT ONLY.
// These are illustrative placeholder values used to build and demo the UI
// before the FastAPI backend and trained model are connected. Coordinates
// are real (Nainital district, Uttarakhand pilot region) but fire locations,
// risk scores, and SHAP-style factor weights below are synthetic examples,
// NOT measured outputs. Replace this file's contents with a real API client
// once Phase 3 training and the backend (Section VI of the paper) are done.
// ---------------------------------------------------------------------------

export const REGION_CENTER = [29.39, 79.46]; // Nainital district, Uttarakhand

export const activeFires = [
  { id: "f1", lat: 29.42, lng: 79.51, confidence: "high", detectedHoursAgo: 3 },
  { id: "f2", lat: 29.36, lng: 79.44, confidence: "nominal", detectedHoursAgo: 9 },
  { id: "f3", lat: 29.31, lng: 79.58, confidence: "high", detectedHoursAgo: 1 },
];

export const predictedSpread = [
  { id: "p1", lat: 29.43, lng: 79.53, radiusKm: 2.4, probability: 0.62 },
  { id: "p2", lat: 29.32, lng: 79.6, radiusKm: 1.6, probability: 0.41 },
];

export const smokeRiskZones = [
  { id: "s1", lat: 29.45, lng: 79.55, radiusKm: 4.2, level: "moderate" },
];

export const villages = [
  {
    id: "v1",
    name: "Sample Village A",
    lat: 29.44, lng: 79.52,
    fireDistanceKm: 3.1,
    smokeRisk: "high",
    aqi: 168,
    spreadRisk: "high",
    dangerRating: "very-high",
    factors: [
      { factor: "Wind toward settlement", weight: 0.34 },
      { factor: "Fire proximity", weight: 0.29 },
      { factor: "Low humidity", weight: 0.21 },
      { factor: "Vegetation dryness", weight: 0.16 },
    ],
  },
  {
    id: "v2",
    name: "Sample Village B",
    lat: 29.34, lng: 79.47,
    fireDistanceKm: 8.4,
    smokeRisk: "low",
    aqi: 92,
    spreadRisk: "moderate",
    dangerRating: "moderate",
    factors: [
      { factor: "Fire proximity", weight: 0.31 },
      { factor: "Terrain slope", weight: 0.27 },
      { factor: "Wind direction (away)", weight: -0.18 },
      { factor: "Recent rainfall", weight: -0.24 },
    ],
  },
  {
    id: "v3",
    name: "Sample Village C",
    lat: 29.29, lng: 79.61,
    fireDistanceKm: 1.8,
    smokeRisk: "moderate",
    aqi: 141,
    spreadRisk: "extreme",
    dangerRating: "extreme",
    factors: [
      { factor: "Fire proximity", weight: 0.42 },
      { factor: "Wind toward settlement", weight: 0.33 },
      { factor: "Vegetation dryness", weight: 0.19 },
      { factor: "Single-road access", weight: 0.06 },
    ],
  },
];

export const evacuationRoutes = [
  {
    id: "r1",
    villageId: "v3",
    path: [
      [29.29, 79.61],
      [29.27, 79.585],
      [29.255, 79.55],
    ],
  },
];

export const shelters = [
  { id: "sh1", name: "Sample Community Hall — Bhowali", lat: 29.373, lng: 79.512, capacity: 150 },
  { id: "sh2", name: "Sample Govt. School — Ramgarh", lat: 29.42, lng: 79.44, capacity: 90 },
  { id: "sh3", name: "Sample Panchayat Bhawan — Dhari", lat: 29.255, lng: 79.545, capacity: 60 },
];

export const telemetry = {
  activeFireCount: activeFires.length,
  highestRiskVillage: "Sample Village C",
  regionAqi: 141,
  lastUpdated: "12 min ago",
};
