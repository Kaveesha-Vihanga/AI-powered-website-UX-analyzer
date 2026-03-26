"""
logger.py — Saves prompt logs to /logs as JSON files.

Each /audit request produces one log file named:
    {ISO_timestamp}_{domain}.json

The log captures the full round-trip: scraped metrics, the exact
system/user prompts, generation config, Gemini's thinking trace,
and the raw model response before Pydantic parsing.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from typing import Optional

from models import PromptLog, ScrapedMetrics
from ai_analyzer import SYSTEM_PROMPT, GEMINI_MODEL, THINKING_BUDGET

# Logs directory — relative to this file's parent (project root)
LOGS_DIR = Path(__file__).parent / "logs"


def save_prompt_log(
    url: str,
    metrics: ScrapedMetrics,
    user_prompt: str,
    raw_thinking_trace: Optional[str],
    raw_model_response: Optional[str],
) -> str:
    """
    Persist a PromptLog as a JSON file in /logs.
    Returns the path to the saved file.
    """
    # Ensure logs directory exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Sanitise domain for filename — strip non-alphanumeric chars
    domain = urlparse(url).netloc or "unknown"
    safe_domain = re.sub(r"[^a-zA-Z0-9_\-.]", "_", domain)

    # Build the filename: 2026-03-26T11:20:00+00:00_example_com.json
    filename = f"{timestamp}_{safe_domain}.json"
    filepath = LOGS_DIR / filename

    log = PromptLog(
        timestamp=timestamp,
        url=url,
        scraped_metrics=metrics.model_dump(),
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        generation_config={
            "model": GEMINI_MODEL,
            "thinking_budget": THINKING_BUDGET,
            "response_mime_type": "application/json",
        },
        raw_thinking_trace=raw_thinking_trace,
        raw_model_response=raw_model_response,
    )

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(log.model_dump(), f, indent=2, ensure_ascii=False)

    return str(filepath)
