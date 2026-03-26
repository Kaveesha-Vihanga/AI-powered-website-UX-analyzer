"""
logger.py — Saves full audit trail to /logs as a per-audit folder.

v2 changes:
- Each audit gets its own folder: logs/{timestamp}_{domain}/
- Saves: prompt_log.json, screenshot.png, scraped_metrics.json
- Returns the log_id (folder name) so the API can reference it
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

LOGS_DIR = Path(__file__).parent / "logs"


def create_log_folder(url: str) -> tuple[str, Path]:
    """
    Create a unique log folder for this audit.
    Returns (log_id, folder_path).
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    domain = urlparse(url).netloc or "unknown"
    safe_domain = re.sub(r"[^a-zA-Z0-9_\-.]", "_", domain)

    log_id = f"{timestamp}_{safe_domain}"
    folder = LOGS_DIR / log_id
    folder.mkdir(parents=True, exist_ok=True)

    return log_id, folder


def save_screenshot(folder: Path, screenshot_bytes: bytes) -> str:
    """Save screenshot PNG to the log folder. Returns file path."""
    path = folder / "screenshot.png"
    with open(path, "wb") as f:
        f.write(screenshot_bytes)
    return str(path)


def save_scraped_metrics(folder: Path, metrics: ScrapedMetrics) -> str:
    """Save scraped metrics as a standalone JSON file. Returns file path."""
    path = folder / "scraped_metrics.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics.model_dump(), f, indent=2, ensure_ascii=False)
    return str(path)


def save_prompt_log(
    folder: Path,
    url: str,
    metrics: ScrapedMetrics,
    user_prompt: str,
    raw_thinking_trace: Optional[str],
    raw_model_response: Optional[str],
    screenshot_saved: bool = False,
    screenshot_path: Optional[str] = None,
) -> str:
    """Save the full prompt log JSON. Returns file path."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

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
        screenshot_saved=screenshot_saved,
        screenshot_path=screenshot_path,
    )

    path = folder / "prompt_log.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log.model_dump(), f, indent=2, ensure_ascii=False)

    return str(path)
