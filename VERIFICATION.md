# FireSight AI — Verification Report

Verification is intentionally reported from the actual build environment, not assumed from the source code.

## Backend

- `python -m compileall -q backend/app backend/tests`: **PASS**.
- `python -m pytest -q`: **BLOCKED during collection** because the environment does not have the declared `apscheduler` dependency installed.
- Installing `backend/requirements.txt`: **BLOCKED** because this environment cannot reach the package index (DNS/network restriction).
- Therefore the full pytest pass count is **not claimed**. The source currently contains 15 endpoint/security tests, but they were not executed successfully here.

## Frontend

- `npm install --offline`: **BLOCKED** because the local npm cache does not contain all locked packages.
- Therefore `npm run build` and browser interaction tests could not honestly be claimed as executed in this environment.

## Browser checks not claimed

The following require an installed browser/runtime and frontend dependencies, so they are **not reported as verified here**:

- live frontend → FastAPI network requests
- 1440px desktop screenshot inspection
- 390px mobile screenshot inspection
- horizontal-overflow check
- marker/list village selection
- Escape close behavior
- legend outside-click/Escape behavior
- every layer toggle
- browser console error count
- offline-backend retry behavior in a real browser
- live OpenStreetMap tile loading

## Map tile policy check

The implementation uses the exact standard OSM raster URL `https://tile.openstreetmap.org/{z}/{x}/{y}.png` and visible attribution. The current OpenStreetMap tile policy also requires responsible use, valid identification/referer behavior from web pages, caching, and prohibits bulk downloading. The browser normally supplies the required Referer/User-Agent behavior; production traffic volume must remain appropriate for the community-funded tile service.

## Data honesty

The application is explicitly in **mock mode**. Sample fire, village, shelter, spread, smoke, and telemetry values are illustrative and are not represented as NASA FIRMS or model predictions. Real ingestion remains disabled until the Phase 1 feasibility audit is complete.
