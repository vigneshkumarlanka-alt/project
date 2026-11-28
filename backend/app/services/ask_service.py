"""
FireSight AI 2.0 — AI Ask Service
===================================

Evidence-grounded question-answering for a selected fire event.

DESIGN PRINCIPLES
-----------------
1. All answers are grounded in the fire's actual intelligence data.
2. An LLM is used ONLY if LLM_PROVIDER and LLM_API_KEY are configured.
3. If LLM is unavailable, a deterministic structured response is returned.
4. The LLM receives a context document — it may summarize, not hallucinate.
5. Secrets are never logged or returned in responses.
6. Rate limiting is enforced at the router level.
7. The service never generates unsupported numerical probabilities,
   causes, locations, or emergency instructions.

EVIDENCE CONTEXT PIPELINE
--------------------------
Selected fire
  -> intelligence API response (all sections)
  -> verification evidence
  -> cause-context analysis
  -> structured context document
  -> LLM or deterministic summary
  -> source-aware answer
  -> frontend

LLM SYSTEM PROMPT
-----------------
When a LLM is configured, the system prompt instructs it to:
  - Only use information from the provided context document
  - Cite source names and observation times
  - State when data is unavailable
  - Distinguish facts, model outputs, interpretations, hypotheses
  - Never generate emergency instructions, numerical probabilities,
    or unsupported causes
  - Never expose credentials or private data
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("firesight.ask_service")

# ---------------------------------------------------------------------------
# LLM configuration (from environment only — no hardcoded keys)
# ---------------------------------------------------------------------------

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
LLM_API_KEY  = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL    = os.getenv("LLM_MODEL", "").strip()


def _llm_configured() -> bool:
    return bool(LLM_PROVIDER) and bool(LLM_API_KEY)


# ---------------------------------------------------------------------------
# Context document builder
# ---------------------------------------------------------------------------

def _build_context_document(
    fire_id: str,
    intelligence: Optional[dict],
    verification: Optional[dict],
    cause_context: Optional[dict],
) -> str:
    """
    Build a structured text document from real data for the LLM context.
    This document is what the LLM uses to answer — it must contain no fabrications.
    """
    sections = [
        f"=== FIRESIGHT AI — FIRE INTELLIGENCE CONTEXT ===",
        f"Fire ID: {fire_id}",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        "",
    ]

    if intelligence:
        fire = intelligence.get("fire") or {}
        location = intelligence.get("location") or {}
        weather = intelligence.get("weather") or {}
        risk = intelligence.get("risk") or {}
        smoke = intelligence.get("smoke") or {}
        spread = intelligence.get("spread_risk") or {}
        aqi = intelligence.get("aqi") or {}
        shelters = intelligence.get("shelters") or []
        ev_score = intelligence.get("evidence_score") or {}
        summary = intelligence.get("intelligence_summary") or {}
        limitations = intelligence.get("limitations") or []
        data_sources = intelligence.get("data_sources") or {}
        forest = intelligence.get("forest") or {}

        sections.append("--- SATELLITE DETECTION ---")
        sections.append(f"Coordinates: ({fire.get('lat')}, {fire.get('lng')})")
        sections.append(f"Confidence: {fire.get('confidence', 'unknown')}")
        sections.append(f"FRP (MW): {fire.get('frp', 'unavailable')}")
        sections.append(f"Satellite: {fire.get('satellite', 'unknown')}")
        sections.append(f"Detected at: {fire.get('detected_at', 'unavailable')}")
        sections.append(f"Source product: {fire.get('source_product', 'unknown')}")
        sections.append("")

        sections.append("--- LOCATION ---")
        sections.append(f"Village: {location.get('village', 'unavailable')}")
        sections.append(f"District: {location.get('district', 'unavailable')}")
        sections.append(f"State: {location.get('state', 'unavailable')}")
        sections.append(f"Geocoding source: {location.get('source', 'none')}")
        sections.append("")

        sections.append("--- WEATHER (at fire coordinates) ---")
        if weather:
            sections.append(f"Temperature: {weather.get('temperature_c', 'unavailable')} C")
            sections.append(f"Humidity: {weather.get('humidity_pct', 'unavailable')} %")
            sections.append(f"Wind: {weather.get('wind_speed_kmh', 'unavailable')} km/h from {weather.get('wind_direction_compass', 'unknown')}")
            sections.append(f"Precipitation: {weather.get('precipitation_mm', 'unavailable')} mm")
            sections.append(f"Condition: {weather.get('condition', 'unavailable')}")
            sections.append(f"Observed at: {weather.get('observed_at', 'unavailable')}")
            sections.append(f"Source: {weather.get('source', 'unknown')}")
        else:
            sections.append("Weather data: unavailable")
        sections.append("")

        sections.append("--- AQI (at fire coordinates) ---")
        if aqi.get("status") == "available":
            sections.append(f"AQI Index: {aqi.get('aqi_index', 'N/A')} ({aqi.get('aqi_label', 'unknown')})")
            sections.append(f"PM2.5: {aqi.get('pm2_5', 'N/A')} ug/m3")
            sections.append(f"PM10: {aqi.get('pm10', 'N/A')} ug/m3")
            sections.append(f"Observed at: {aqi.get('observed_at', 'unavailable')}")
        else:
            sections.append(f"AQI data: unavailable (reason: {aqi.get('reason', 'not configured')})")
        sections.append("")

        sections.append("--- FIRE RISK ASSESSMENT ---")
        sections.append(f"Risk level: {risk.get('risk_level', 'unavailable')}")
        sections.append(f"Contributing factors: {'; '.join(risk.get('factors', [])) or 'none identified'}")
        sections.append(f"Mitigating factors: {'; '.join(risk.get('mitigating', [])) or 'none'}")
        sections.append(f"Inputs used: {risk.get('inputs_used', 0)}")
        sections.append(f"Note: {risk.get('calculation_note', 'N/A')}")
        sections.append("")

        sections.append("--- SMOKE RISK PROXY ---")
        sections.append(f"Status: {smoke.get('status', 'unavailable')}")
        if smoke.get("status") == "available":
            sections.append(f"Risk level: {smoke.get('risk_level', 'unknown')}")
            sections.append(f"Wind direction: {smoke.get('wind_direction', 'unavailable')}")
            sections.append(f"Wind speed: {smoke.get('wind_speed_kmh', 'unavailable')} km/h")
            sections.append(f"Estimated radius: {smoke.get('estimated_affected_radius_km', 'N/A')} km")
            sections.append(f"Plume: {smoke.get('plume_description', 'N/A')}")
            sections.append(f"Source: {smoke.get('source', 'unknown')}")
            sections.append(f"DISCLAIMER: {smoke.get('disclaimer', 'This is a fire-associated estimate, not confirmed smoke detection.')}")
        sections.append("")

        sections.append("--- ML SPREAD PREDICTION ---")
        sections.append(f"Available: {spread.get('available', False)}")
        if spread.get("available"):
            sections.append(f"Model: {spread.get('model_arch', 'unknown')}")
            sections.append(f"Region: {spread.get('region', 'unknown')}")
            sections.append(f"Predicted cells: {spread.get('zone_count', 0)}")
            sections.append(f"Note: {spread.get('note', '')}")
        else:
            sections.append(f"Reason unavailable: {spread.get('reason', 'not applicable')}")
        sections.append("DISCLAIMER: Model prediction is not confirmation of a real fire or spread event.")
        sections.append("")

        sections.append("--- FOREST CONTEXT ---")
        sections.append(f"GIS status: {forest.get('status', 'unknown')}")
        sections.append(f"Forest class: {forest.get('class', 'unavailable')}")
        sections.append(f"GIS source: {forest.get('gis_source', 'development_approximation')}")
        sections.append(f"DISCLAIMER: {forest.get('gis_disclaimer', 'This is an approximate development forest GIS layer, not official FSI data.')}")
        sections.append("")

        sections.append("--- NEARBY REFERENCE SHELTERS ---")
        if shelters:
            for s in shelters[:5]:
                sections.append(f"  - {s.get('name', 'unknown')}: {s.get('distance_km', '?')} km (source: reference, availability: unknown)")
        else:
            sections.append("No shelters within 20 km of this fire location.")
        sections.append("DISCLAIMER: Shelters are reference data — not verified emergency facilities.")
        sections.append("")

        sections.append("--- EVIDENCE SCORE ---")
        if ev_score:
            sections.append(f"Score: {ev_score.get('score', 'N/A')}/100 ({ev_score.get('confidence_label', 'unknown')})")
            sections.append(f"Note: {ev_score.get('weights_note', 'Heuristic score — not a scientific fire probability.')}")
        sections.append("")

        sections.append("--- KNOWN LIMITATIONS ---")
        for lim in limitations:
            sections.append(f"  * {lim}")
        sections.append("")

        sections.append("--- DATA SOURCES ---")
        for k, v in (data_sources.items() if isinstance(data_sources, dict) else []):
            sections.append(f"  {k}: {v}")
        sections.append("")

    # Verification section
    if verification:
        v = verification.get("verification") or {}
        det = verification.get("detection") or {}
        temporal = verification.get("temporal_evidence") or {}
        forest_ctx = verification.get("forest_context") or {}
        indep = verification.get("independent_validation") or {}

        sections.append("--- VERIFICATION ---")
        sections.append(f"Status: {v.get('status', 'uncertain')}")
        sections.append(f"Evidence items: {'; '.join(v.get('evidence', [])) or 'none'}")
        sections.append(f"Temporal evidence: {temporal.get('nearby_count', 0)} additional detections within 10 km")
        sections.append(f"Forest GIS: {forest_ctx.get('filter_status', 'unavailable')}")
        sections.append(f"Independent validation: {indep.get('status', 'unavailable')}")
        sections.append(f"Note: {indep.get('note', 'No independent ground-truth is available.')}")
        sections.append("")

    # Cause-context section
    if cause_context:
        sections.append("--- ENVIRONMENTAL CAUSE-CONTEXT ---")
        sections.append(f"Actual cause: {cause_context.get('actual_cause', 'UNKNOWN')}")
        sections.append(f"Cause determination: {cause_context.get('cause_determination', '')}")
        sections.append("Ignition risk factors:")
        for f in cause_context.get("ignition_risk_factors", []):
            sections.append(f"  * {f}")
        sections.append("Spread risk factors:")
        for f in cause_context.get("spread_risk_factors", []):
            sections.append(f"  * {f}")
        sections.append("Possible explanations (HYPOTHESES ONLY):")
        for exp in cause_context.get("possible_explanations", []):
            sections.append(f"  - {exp.get('label')}: {exp.get('caveat', '')}")
        sections.append(f"Disclaimer: {cause_context.get('disclaimer', '')}")
        sections.append("")

    sections.append("=== END OF CONTEXT DOCUMENT ===")
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Deterministic fallback answer
# ---------------------------------------------------------------------------

SUPPORTED_QUESTIONS = {
    "is this fire confirmed": "fire_confirmation",
    "is the fire confirmed": "fire_confirmation",
    "is this a real fire": "fire_confirmation",
    "what evidence supports": "evidence_support",
    "why is this fire uncertain": "uncertainty",
    "why is it uncertain": "uncertainty",
    "why might this region": "region_risk",
    "what is the difference between ignition": "ignition_vs_spread",
    "ignition risk and spread risk": "ignition_vs_spread",
    "what data is missing": "missing_data",
    "what information is missing": "missing_data",
    "which villages are near": "nearby_villages",
    "nearby settlements": "nearby_villages",
    "what is the source of the weather": "weather_source",
    "weather source": "weather_source",
    "what evidence would help verify": "verification_steps",
    "how to verify": "verification_steps",
    "how does the model estimate spread": "model_explanation",
    "model spread": "model_explanation",
    "what are the limitations": "limitations",
    "limitations of this prediction": "limitations",
}


def _deterministic_answer(
    question: str,
    intelligence: Optional[dict],
    verification: Optional[dict],
    cause_context: Optional[dict],
    fire_id: str,
) -> dict:
    """
    Generate a deterministic, evidence-grounded answer without LLM.
    Maps the question to a handler and extracts data from intelligence objects.
    """
    q_lower = question.lower().strip()
    topic = None
    for pattern, t in SUPPORTED_QUESTIONS.items():
        if pattern in q_lower:
            topic = t
            break

    fire_data = (intelligence or {}).get("fire") or {}
    weather = (intelligence or {}).get("weather") or {}
    smoke = (intelligence or {}).get("smoke") or {}
    spread = (intelligence or {}).get("spread_risk") or {}
    shelters = (intelligence or {}).get("shelters") or []
    limitations = (intelligence or {}).get("limitations") or []
    ev_score = (intelligence or {}).get("evidence_score") or {}
    verif = (verification or {}).get("verification") or {}

    if topic == "fire_confirmation":
        status = verif.get("status", "uncertain")
        evidence = verif.get("evidence", [])
        confidence = fire_data.get("confidence", "unknown")
        frp = fire_data.get("frp")
        answer = (
            f"This fire event is NOT independently confirmed. The current verification "
            f"status is '{status.upper()}'.\n\n"
            f"What we know:\n"
            f"- A NASA FIRMS satellite thermal anomaly was detected at ({fire_data.get('lat')}, {fire_data.get('lng')}).\n"
            f"- Satellite confidence: {confidence}\n"
        )
        if frp:
            answer += f"- Fire Radiative Power: {frp:.1f} MW\n"
        if evidence:
            answer += f"- Supporting evidence: {'; '.join(evidence)}\n"
        answer += (
            "\nA FIRMS detection is a satellite thermal anomaly — not automatic confirmation "
            "of a wildfire. No independent ground-truth validation source is currently "
            "integrated. Absence of a news report or web search result does not mean "
            "the detection is false."
        )

    elif topic == "uncertainty":
        answer = (
            f"The verification status is '{verif.get('status', 'uncertain').upper()}' because:\n\n"
            "1. The primary evidence is a NASA FIRMS satellite thermal anomaly — valid but not "
            "automatically a confirmed wildfire.\n"
            "2. No independent ground-truth validation source is integrated. NDMA, State DFO, "
            "and NRSC records are not publicly accessible in real-time.\n"
            "3. Additional FIRMS detections in the same area provide temporal evidence but "
            "NOT independent corroboration — they are all from the same satellite system.\n\n"
            "Uncertainty is the scientifically honest state when independent validation is unavailable."
        )

    elif topic == "evidence_support":
        evidence = verif.get("evidence", [])
        temporal = (verification or {}).get("temporal_evidence") or {}
        score = ev_score.get("score")
        answer = "Evidence currently supporting this fire detection:\n\n"
        for e in evidence:
            answer += f"  * {e}\n"
        if temporal.get("nearby_count", 0) > 0:
            answer += f"\nAdditional: {temporal['nearby_count']} other FIRMS detections within 10 km.\n"
            answer += "Note: These are from the same satellite system — they provide temporal evidence, not independent corroboration.\n"
        if score is not None:
            answer += f"\nEvidence score: {score}/100 ({ev_score.get('confidence_label', '')}) — "
            answer += "this is a heuristic score, not a scientific fire probability."

    elif topic == "region_risk":
        ignition_factors = (cause_context or {}).get("ignition_risk_factors", [])
        season = (cause_context or {}).get("season_context", {})
        answer = "Environmental conditions that may have contributed to fire risk in this region:\n\n"
        if ignition_factors:
            for f in ignition_factors:
                answer += f"  * {f}\n"
        else:
            answer += "  Insufficient weather data to assess environmental risk factors.\n"
        if season.get("note"):
            answer += f"\nSeasonal context: {season['note']}\n"
        answer += (
            "\nIMPORTANT: These conditions describe RISK — they do not establish the actual "
            "cause of this fire. The actual ignition cause is UNKNOWN."
        )

    elif topic == "ignition_vs_spread":
        answer = (
            "IGNITION RISK: The likelihood that a fire will start, based on fuel dryness, "
            "temperature, humidity, and potential ignition sources. Low humidity, high temperature, "
            "and dry vegetation increase ignition risk.\n\n"
            "SPREAD RISK: Once ignited, how fast and far a fire might travel. Wind speed, "
            "direction, fuel connectivity, and terrain determine spread rate. The AttentionConvLSTM "
            "model predicts spread at the regional level using 3 days of FIRMS spatial observations.\n\n"
            "These are distinct: a fire can start easily (high ignition risk) but spread slowly "
            "(low spread risk) due to calm wind, or vice versa."
        )

    elif topic == "missing_data":
        missing = (cause_context or {}).get("missing_information", []) or limitations
        answer = "Information that would improve this analysis:\n\n"
        for m in (missing or limitations)[:8]:
            answer += f"  * {m}\n"

    elif topic == "nearby_villages":
        answer = f"Reference shelters and locations within 20 km of fire {fire_id}:\n\n"
        if shelters:
            for s in shelters[:5]:
                answer += f"  - {s.get('name', 'unknown')}: {s.get('distance_km', '?'):.1f} km\n"
            answer += (
                "\nNote: These are reference data locations, not verified emergency shelters. "
                "Distances are straight-line (Haversine) estimates."
            )
        else:
            answer += "No reference locations found within 20 km of this fire."

    elif topic == "weather_source":
        if weather:
            answer = (
                f"Weather data for this fire:\n"
                f"  Source: {weather.get('source', 'OpenWeather')}\n"
                f"  Observed at: {weather.get('observed_at', 'unavailable')}\n"
                f"  Temperature: {weather.get('temperature_c', 'N/A')} C\n"
                f"  Humidity: {weather.get('humidity_pct', 'N/A')} %\n"
                f"  Wind: {weather.get('wind_speed_kmh', 'N/A')} km/h from {weather.get('wind_direction_compass', 'unknown')}\n\n"
                "Note: This is current weather at the fire coordinates. It may not reflect "
                "conditions at the time the fire started."
            )
        else:
            answer = (
                "Weather data is currently unavailable for this fire location. "
                "Ensure OPENWEATHER_API_KEY is configured in backend/.env."
            )

    elif topic == "verification_steps":
        answer = (
            "Steps to verify this fire event:\n\n"
            "1. Check the NDMA Incident Report portal: https://ndma.gov.in\n"
            "2. Contact the local Forest Department office for the district/state.\n"
            "3. Check state disaster management authority reports.\n"
            "4. Review recent news from trusted local outlets for the detected district.\n"
            "5. Check ISRO BHUVAN fire hotspot viewer: https://bhuvan.nrsc.gov.in\n\n"
            "DO NOT rely on general web searches as fire confirmation. "
            "A lack of news articles does not mean the detection is false."
        )

    elif topic == "model_explanation":
        answer = (
            f"The AttentionConvLSTM_L3 model is a regional fire spread predictor:\n\n"
            f"  Available for fire: {spread.get('available', False)}\n"
        )
        if spread.get("available"):
            answer += (
                f"  Region: {spread.get('region', 'unknown')}\n"
                f"  Predicted spread cells: {spread.get('zone_count', 0)}\n"
                f"  Note: {spread.get('note', '')}\n\n"
            )
        else:
            answer += f"  Reason unavailable: {spread.get('reason', 'not applicable to this location')}\n\n"
        answer += (
            "Model details:\n"
            "  - Architecture: AttentionConvLSTM with 3-layer sequence\n"
            "  - Training: Stage 5 India fine-tuned checkpoint\n"
            "  - Best IoU: 0.1278 (modest performance)\n"
            "  - Input: 3 days of daily binary fire occurrence grids\n"
            "  - Weather/AQI are NOT model inputs\n\n"
            "IMPORTANT: A model prediction is NOT confirmation that a fire is real or will spread. "
            "The model is labeled as experimental."
        )

    elif topic == "limitations":
        answer = "Known limitations of this system:\n\n"
        for lim in (limitations or [])[:10]:
            answer += f"  * {lim}\n"

    else:
        # Generic fallback for unrecognized questions
        answer = (
            f"I can answer questions about fire {fire_id} based on available data.\n\n"
            "Suggested questions:\n"
            "  - Is this fire confirmed?\n"
            "  - What evidence supports this event?\n"
            "  - Why is this fire considered uncertain?\n"
            "  - Why might this region have elevated fire risk?\n"
            "  - What is the difference between ignition risk and spread risk?\n"
            "  - What data is missing?\n"
            "  - Which reference shelters are nearby?\n"
            "  - What is the source of the weather information?\n"
            "  - How does the model estimate spread?\n"
            "  - What are the limitations of this prediction?\n"
        )
        if not intelligence:
            answer = (
                "No fire intelligence data is available yet. "
                "Please select a fire and wait for data to load."
            )

    return {
        "answer": answer,
        "sources": _extract_sources(intelligence, verification),
        "answer_type": "deterministic",
        "llm_used": False,
        "topic": topic or "general",
    }


def _extract_sources(
    intelligence: Optional[dict],
    verification: Optional[dict],
) -> list:
    """Extract source citations from intelligence data."""
    sources = []
    if intelligence:
        fire = intelligence.get("fire") or {}
        weather = intelligence.get("weather") or {}
        data_sources = intelligence.get("data_sources") or {}

        if fire.get("detected_at"):
            sources.append({
                "name": data_sources.get("fire", "NASA FIRMS"),
                "type": "satellite",
                "observed_at": fire.get("detected_at"),
            })
        if weather.get("observed_at"):
            sources.append({
                "name": data_sources.get("weather", "OpenWeather"),
                "type": "weather",
                "observed_at": weather.get("observed_at"),
            })
        aqi = intelligence.get("aqi") or {}
        if aqi.get("status") == "available" and aqi.get("observed_at"):
            sources.append({
                "name": "OpenWeather Air Pollution API",
                "type": "aqi",
                "observed_at": aqi.get("observed_at"),
            })
    return sources


# ---------------------------------------------------------------------------
# LLM call (optional)
# ---------------------------------------------------------------------------

async def _call_llm(
    question: str,
    context_document: str,
    fire_id: str,
) -> Optional[str]:
    """
    Call the configured LLM provider with the context document.
    Returns the LLM answer string, or None if the call fails.

    The LLM receives a strict system prompt and the context document.
    It cannot access the internet or any data outside the context.
    """
    if not _llm_configured():
        return None

    system_prompt = (
        "You are FireSight AI, an evidence-grounded wildfire intelligence assistant. "
        "You must ONLY use information provided in the CONTEXT DOCUMENT below. "
        "You must NOT fabricate weather values, locations, probabilities, or causes. "
        "You must NOT generate emergency instructions or evacuation orders. "
        "You must NOT expose any API keys, credentials, or sensitive data. "
        "When data is unavailable, say so clearly. "
        "Cite source names and observation timestamps from the context when available. "
        "Distinguish facts (from real data), model outputs (predictions), "
        "interpretations (derived from data), and hypotheses (possible explanations). "
        "Keep answers concise and suitable for a nontechnical audience."
    )

    full_prompt = (
        f"CONTEXT DOCUMENT:\n{context_document}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Answer based ONLY on the context document above."
    )

    try:
        if LLM_PROVIDER == "openai":
            return await _call_openai(system_prompt, full_prompt)
        elif LLM_PROVIDER in ("google", "gemini"):
            return await _call_google(system_prompt, full_prompt)
        else:
            logger.warning("Unknown LLM_PROVIDER %r — skipping LLM call", LLM_PROVIDER)
            return None
    except Exception as exc:
        logger.warning("LLM call failed for fire=%s: %s — falling back to deterministic", fire_id, exc)
        return None


async def _call_openai(system_prompt: str, prompt: str) -> str:
    """Call OpenAI chat completion API."""
    import httpx
    model = LLM_MODEL or "gpt-4o-mini"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 1000,
        "temperature": 0.2,
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            timeout=30.0,
        )
    if response.status_code != 200:
        raise ValueError(f"OpenAI returned HTTP {response.status_code}")
    return response.json()["choices"][0]["message"]["content"]


async def _call_google(system_prompt: str, prompt: str) -> str:
    """Call Google Generative AI (Gemini) API."""
    import httpx
    model = LLM_MODEL or "gemini-1.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1000},
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(
            url,
            json=payload,
            params={"key": LLM_API_KEY},
            timeout=30.0,
        )
    if response.status_code != 200:
        raise ValueError(f"Google AI returned HTTP {response.status_code}")
    return response.json()["candidates"][0]["content"]["parts"][0]["text"]


# ---------------------------------------------------------------------------
# Main public interface
# ---------------------------------------------------------------------------

async def answer_question(
    question: str,
    fire_id: str,
    intelligence: Optional[dict] = None,
    verification: Optional[dict] = None,
    cause_context: Optional[dict] = None,
) -> dict:
    """
    Answer a user question about a specific fire event.

    Parameters
    ----------
    question : str
        The user's natural language question.
    fire_id : str
        The fire ID this question relates to.
    intelligence : dict or None
        Response from GET /api/fires/{id}/intelligence.
    verification : dict or None
        Response from GET /api/fires/{id}/verification.
    cause_context : dict or None
        Response from GET /api/fires/{id}/cause-context.

    Returns
    -------
    dict with:
        answer, sources, answer_type ("llm" or "deterministic"),
        llm_used (bool), topic, asked_at
    """
    if not question or not question.strip():
        return {
            "answer": "Please enter a question about the selected fire.",
            "sources": [],
            "answer_type": "validation",
            "llm_used": False,
            "topic": None,
            "asked_at": datetime.now(timezone.utc).isoformat(),
        }

    # Build context document for LLM (also used for deterministic logging)
    context_doc = _build_context_document(fire_id, intelligence, verification, cause_context)

    # Attempt LLM if configured
    llm_answer = None
    if _llm_configured():
        llm_answer = await _call_llm(question, context_doc, fire_id)

    if llm_answer:
        sources = _extract_sources(intelligence, verification)
        result = {
            "answer": llm_answer,
            "sources": sources,
            "answer_type": "llm",
            "llm_used": True,
            "llm_provider": LLM_PROVIDER,
            "llm_model": LLM_MODEL or "(default)",
            "topic": None,
            "context_grounded": True,
            "note": (
                "This answer was generated by a language model from the evidence context document. "
                "Verify any specific data values against the structured sections above."
            ),
        }
    else:
        # Deterministic fallback
        result = _deterministic_answer(
            question=question,
            intelligence=intelligence,
            verification=verification,
            cause_context=cause_context,
            fire_id=fire_id,
        )
        if _llm_configured():
            result["note"] = "LLM call failed — using deterministic evidence-based response."

    result["asked_at"] = datetime.now(timezone.utc).isoformat()
    result["fire_id"] = fire_id
    result["question"] = question

    return result
