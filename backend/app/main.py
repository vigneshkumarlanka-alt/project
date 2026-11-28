from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import fires, villages, shelters, telemetry, admin, monitoring, verification
from app.scheduler import start_scheduler, stop_scheduler


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Step 0: Environment check — logs CONFIGURED/MISSING, never actual values ──
    from app.startup_check import check_env
    check_env()

    # ── Step 1: Start background refresh scheduler ────────────────────────────
    start_scheduler()

    # ── Step 2: Optionally warm up ML model (only in LIVE mode) ──────────────
    import asyncio, os
    if os.getenv("USE_MOCK_DATA", "true").strip().lower() != "false":
        pass  # DEMO mode — no model warm-up needed
    else:
        try:
            from app.services.spread_predictor import warmup_default
            await asyncio.get_event_loop().run_in_executor(None, warmup_default)
        except Exception as exc:
            import logging
            logging.getLogger("firesight.main").warning(
                "Spread predictor warmup skipped: %s", exc
            )
    yield
    stop_scheduler()


app = FastAPI(
    title="FireSight AI API",
    description=(
        "Backend for the FireSight AI wildfire disaster-intelligence platform. "
        "Serves near-real-time NASA FIRMS fire detections enriched with "
        "reverse-geocoded village information and current weather data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — scoped to local dev servers.
# Add your deployed frontend origin before shipping to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:4173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(fires.router, prefix="/api")
app.include_router(villages.router, prefix="/api")
app.include_router(shelters.router, prefix="/api")
app.include_router(telemetry.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(monitoring.router, prefix="/api")
app.include_router(verification.router, prefix="/api")


@app.get("/api/health", tags=["health"])
def health():
    """
    Lightweight health check endpoint.

    Returns API key status as CONFIGURED/MISSING — never exposes actual keys.
    """
    from app.services.external_apis import status as data_status
    from app.data.live_store import store
    from app.startup_check import check_env

    ext_status = data_status()
    env_check = check_env()

    return {
        "status": "ok",
        "mode": ext_status["mode"],
        "services": {
            "firms":   "configured" if env_check["FIRMS_MAP_KEY"] == "CONFIGURED" else "missing",
            "weather": "configured" if env_check["OPENWEATHER_API_KEY"] == "CONFIGURED" else "missing",
        },
        "firms_configured": ext_status["firms_key_configured"],
        "weather_configured": ext_status["openweather_key_configured"],
        "freshness": store.freshness_status(),
        "fire_count": len(store.get_fires()),
    }
