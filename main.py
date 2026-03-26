"""
main.py — FastAPI app with /audit and /chat endpoints.

v2 changes:
- POST /chat endpoint for follow-up conversation about audit results
- Saves screenshots + scraped metrics to log folders
- In-memory audit store for chat context
- Never returns 500 — all errors are structured JSON
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from models import (
    AuditRequest, AuditResponse, AuditErrorResponse, AuditPartialResponse,
    ScrapedMetrics, ScrapedError, ChatRequest, ChatResponse,
)
from scraper import scrape_page
from ai_analyzer import analyze_page, chat_followup
from logger import create_log_folder, save_screenshot, save_scraped_metrics, save_prompt_log


# ─── In-memory store for audit results (enables chat follow-ups) ──────────────
# Maps audit_url -> { "metrics": dict, "insights": dict, "chat_history": list }
_audit_store: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="AI Website Audit Tool",
    description="Scrape a webpage, extract metrics, get AI insights, and chat about the results.",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ─── URL validation ───────────────────────────────────────────────────────────

_URL_REGEX = re.compile(
    r"^https?://"
    r"[a-zA-Z0-9\-.]+"
    r"(\.[a-zA-Z]{2,})"
    r"(:\d+)?"
    r"(/.*)?$"
)

def _is_valid_url(url: str) -> bool:
    return bool(_URL_REGEX.match(url))


# ─── POST /audit ──────────────────────────────────────────────────────────────

@app.post("/audit")
async def audit(request: AuditRequest):
    url = request.url.strip()

    if not _is_valid_url(url):
        return JSONResponse(
            status_code=422,
            content=AuditErrorResponse(
                url=url, code=422, message="Invalid URL format. Must start with http:// or https://."
            ).model_dump(),
        )

    # ── Scrape ────────────────────────────────────────────────────────────
    try:
        result, screenshot = await scrape_page(url)
    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content=AuditErrorResponse(
                url=url, code=0, message=f"Scraping failed unexpectedly: {str(exc)}"
            ).model_dump(),
        )

    if isinstance(result, ScrapedError):
        return JSONResponse(
            status_code=200,
            content=AuditErrorResponse(
                url=url, code=result.status_code, message=result.message
            ).model_dump(),
        )

    metrics: ScrapedMetrics = result
    screenshot_used = screenshot is not None

    # ── Create log folder and save artifacts ──────────────────────────────
    try:
        log_id, log_folder = create_log_folder(url)
        save_scraped_metrics(log_folder, metrics)

        screenshot_path = None
        if screenshot:
            screenshot_path = save_screenshot(log_folder, screenshot)
            print(f"[LOG] Screenshot saved to {screenshot_path}")
        else:
            print("[LOG] No screenshot captured — Playwright may have failed")
    except Exception as exc:
        print(f"[LOG] Failed to save log artifacts: {exc}")
        log_id = ""
        log_folder = None
        screenshot_path = None

    # ── AI analysis ───────────────────────────────────────────────────────
    try:
        analysis_result = await analyze_page(metrics, screenshot)
    except Exception as exc:
        # Save what we can even if AI fails
        if log_folder:
            try:
                save_prompt_log(
                    folder=log_folder, url=url, metrics=metrics,
                    user_prompt="(AI call failed)",
                    raw_thinking_trace=None, raw_model_response=None,
                    screenshot_saved=screenshot_used, screenshot_path=screenshot_path,
                )
            except Exception:
                pass

        return JSONResponse(
            status_code=200,
            content=AuditPartialResponse(
                url=url, scraped_metrics=metrics,
                ai_error=f"AI analysis failed: {str(exc)}",
                screenshot_used=screenshot_used,
            ).model_dump(),
        )

    # ── Save prompt log ───────────────────────────────────────────────────
    if log_folder:
        try:
            save_prompt_log(
                folder=log_folder, url=url, metrics=metrics,
                user_prompt=analysis_result.user_prompt,
                raw_thinking_trace=analysis_result.raw_thinking_trace,
                raw_model_response=analysis_result.raw_model_response,
                screenshot_saved=screenshot_used, screenshot_path=screenshot_path,
            )
        except Exception:
            pass

    # ── Store audit context for chat ──────────────────────────────────────
    _audit_store[url] = {
        "metrics": metrics.model_dump(),
        "insights": analysis_result.insights.model_dump(),
        "chat_history": [],
    }

    # ── Return response ───────────────────────────────────────────────────
    return JSONResponse(
        status_code=200,
        content=AuditResponse(
            url=url, scraped_metrics=metrics,
            ai_insights=analysis_result.insights,
            screenshot_used=screenshot_used, log_id=log_id,
        ).model_dump(),
    )


# ─── POST /chat ──────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(request: ChatRequest):
    """Handle follow-up questions about an audit result."""
    audit_url = request.audit_url.strip()
    message = request.message.strip()

    if not message:
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty."},
        )

    # Check if we have audit context for this URL
    if audit_url not in _audit_store:
        return JSONResponse(
            status_code=404,
            content={"error": "No audit found for this URL. Run an audit first."},
        )

    store = _audit_store[audit_url]

    try:
        reply, thinking_trace = await chat_followup(
            message=message,
            audit_context=store,
            chat_history=store["chat_history"],
        )

        # Append to chat history for context continuity
        store["chat_history"].append({"role": "user", "text": message})
        store["chat_history"].append({"role": "model", "text": reply})

        # Keep history manageable (last 20 messages)
        if len(store["chat_history"]) > 20:
            store["chat_history"] = store["chat_history"][-20:]

        return JSONResponse(
            status_code=200,
            content=ChatResponse(reply=reply, thinking_trace=thinking_trace).model_dump(),
        )

    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content=ChatResponse(reply=f"Sorry, I couldn't process that: {str(exc)}").model_dump(),
        )


# ─── Root redirect ────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/index.html")
