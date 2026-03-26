"""
main.py — FastAPI application with a single POST /audit endpoint.

Flow:
  1. Validate the incoming URL
  2. Scrape the page (HTML + screenshot)
  3. Run AI analysis on the scraped metrics
  4. Log the full prompt interaction
  5. Return structured JSON (success / partial / error)

The app NEVER returns a raw 500 — every failure path is caught
and returned as a structured JSON response.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from models import (
    AuditRequest,
    AuditResponse,
    AuditErrorResponse,
    AuditPartialResponse,
    ScrapedMetrics,
    ScrapedError,
)
from scraper import scrape_page
from ai_analyzer import analyze_page
from logger import save_prompt_log


# ─── Lifespan — placeholder for future startup/shutdown hooks ────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="AI Website Audit Tool",
    description="Scrape a webpage, extract metrics, and get AI-powered UX/SEO insights.",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─── URL validation helper ────────────────────────────────────────────────────

_URL_REGEX = re.compile(
    r"^https?://"           # scheme
    r"[a-zA-Z0-9\-.]+"     # domain
    r"(\.[a-zA-Z]{2,})"    # TLD
    r"(:\d+)?"             # optional port
    r"(/.*)?$"              # optional path
)


def _is_valid_url(url: str) -> bool:
    """Basic URL format validation — must be http(s) with a real-looking domain."""
    return bool(_URL_REGEX.match(url))


# ─── POST /audit ──────────────────────────────────────────────────────────────

@app.post("/audit")
async def audit(request: AuditRequest):
    """
    Main endpoint. Accepts a URL, scrapes it, runs AI analysis,
    and returns the full audit report.
    """
    url = request.url.strip()

    # ── 1. Validate URL ──────────────────────────────────────────────────
    if not _is_valid_url(url):
        return JSONResponse(
            status_code=422,
            content=AuditErrorResponse(
                url=url, code=422, message="Invalid URL format. Must start with http:// or https://."
            ).model_dump(),
        )

    # ── 2. Scrape the page ───────────────────────────────────────────────
    try:
        result, screenshot = await scrape_page(url)
    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content=AuditErrorResponse(
                url=url, code=0, message=f"Scraping failed unexpectedly: {str(exc)}"
            ).model_dump(),
        )

    # If scraper returned an error model, stop here
    if isinstance(result, ScrapedError):
        return JSONResponse(
            status_code=200,
            content=AuditErrorResponse(
                url=url, code=result.status_code, message=result.message
            ).model_dump(),
        )

    metrics: ScrapedMetrics = result
    screenshot_used = screenshot is not None

    # ── 3. Run AI analysis ───────────────────────────────────────────────
    try:
        analysis_result = await analyze_page(metrics, screenshot)
    except Exception as exc:
        # AI failed — return partial response with metrics only
        # Still log what we can
        try:
            save_prompt_log(
                url=url,
                metrics=metrics,
                user_prompt="(AI call failed before prompt was sent)",
                raw_thinking_trace=None,
                raw_model_response=None,
            )
        except Exception:
            pass  # logging failure shouldn't block the response

        return JSONResponse(
            status_code=200,
            content=AuditPartialResponse(
                url=url,
                scraped_metrics=metrics,
                ai_error=f"AI analysis failed: {str(exc)}",
                screenshot_used=screenshot_used,
            ).model_dump(),
        )

    # ── 4. Log the full interaction ──────────────────────────────────────
    try:
        save_prompt_log(
            url=url,
            metrics=metrics,
            user_prompt=analysis_result.user_prompt,
            raw_thinking_trace=analysis_result.raw_thinking_trace,
            raw_model_response=analysis_result.raw_model_response,
        )
    except Exception:
        pass  # logging failure is non-critical

    # ── 5. Return success response ───────────────────────────────────────
    return JSONResponse(
        status_code=200,
        content=AuditResponse(
            url=url,
            scraped_metrics=metrics,
            ai_insights=analysis_result.insights,
            screenshot_used=screenshot_used,
        ).model_dump(),
    )


# ─── Root redirect to frontend ───────────────────────────────────────────────

@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")
