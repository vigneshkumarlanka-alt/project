# FireSight AI — Backend (Phase 4)

FastAPI backend serving the FireSight AI dashboard. Currently returns
illustrative sample data matching the exact shape the frontend already
expects — see `app/data/sample_store.py`.

## Run locally
```
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs (interactive): http://localhost:8000/docs

## Run tests
```
pytest tests/ -v
```
15 tests, all passing — covers every endpoint, the 404 case, and the
auth/rate-limit gate on `/api/refresh`.

## Endpoints
| Method | Path | Auth |
|---|---|---|
| GET | `/api/health` | none |
| GET | `/api/fires` | none |
| GET | `/api/predicted-spread` | none |
| GET | `/api/smoke-risk` | none |
| GET | `/api/villages` | none |
| GET | `/api/villages/{id}` | none |
| GET | `/api/shelters` | none |
| GET | `/api/evacuation-routes` | none |
| GET | `/api/telemetry` | none |
| GET | `/api/danger-rating` | none |
| POST | `/api/refresh` | **`X-API-Key` header + rate-limited (5/min/IP)** |

Every read endpoint is intentionally public — see `app/security.py` for the
reasoning (public dashboard, gated triggers). Set `REFRESH_API_KEY` in your
environment before deploying; the default (`dev-only-change-me`) is for
local development only.

## Connecting the frontend
Replace `src/data/sampleData.js` in the frontend project with a small API
client, e.g.:
```js
export async function getVillages() {
  const res = await fetch("http://localhost:8000/api/villages");
  return res.json();
}
```
Every schema in `app/schemas.py` matches `sampleData.js`'s object shapes
field-for-field, so no frontend component code needs to change — only the
data-fetching layer.

## Going from sample data to real data
1. Complete the Phase 1 feasibility audit (see `firms_feasibility_audit.py`
   from earlier in this project) and register a FIRMS `MAP_KEY`.
2. Implement the functions in `app/services/external_apis.py` (currently
   stubs that raise `NotImplementedError`).
3. Point `app/data/sample_store.py`'s functions at the real pipeline/model
   output instead of the hardcoded lists.
4. Add a scheduled job (APScheduler is already a dependency) that calls
   `external_apis` on an interval and writes results to a real cache —
   this is what `/api/refresh` should eventually trigger.

## Known discrepancy with the frontend's standalone sample data
The frontend's `sampleData.js` hardcodes `regionAqi: 141`. This backend
*computes* it (max AQI across villages, currently 168). Once the frontend
is switched to fetch from this API, that discrepancy disappears — it's a
byproduct of the two sample datasets currently existing independently.
