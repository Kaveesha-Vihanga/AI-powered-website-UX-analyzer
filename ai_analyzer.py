"""
ai_analyzer.py — All Gemini AI logic. Zero scraping dependencies.

Responsibilities:
1. Accept ScrapedMetrics + optional screenshot bytes
2. Build a structured prompt from the metrics
3. Make ONE Gemini 2.5 Flash API call with JSON output mode + thinking budget
4. Parse the response into AuditInsights
5. Return insights + raw thinking trace + raw response for logging
"""

from __future__ import annotations

import json
import os
import base64
from typing import Optional
from dataclasses import dataclass

from dotenv import load_dotenv
from google import genai
from google.genai import types

from models import ScrapedMetrics, AuditInsights

load_dotenv()

# ─── Constants ────────────────────────────────────────────────────────────────

GEMINI_MODEL = "gemini-2.5-flash"
THINKING_BUDGET = 6000

SYSTEM_PROMPT = """You are a senior web strategist and UX analyst at a high-performance digital marketing agency.
You specialize in SEO structure, conversion optimization, content clarity, and UX critique.

You will receive:
- Structured JSON metrics extracted deterministically from a webpage
- A short text extract from the top of the page
- Optionally: a screenshot of the page

Your job:
1. Analyze the page across 5 dimensions: SEO structure, messaging clarity, CTA usage, content depth, UX/structural concerns
2. Ground EVERY insight in the provided metrics — always cite specific numbers
3. Be specific and non-generic. Do not say "add more headings" — say "only 1 H1 and 0 H2s found; the content has no scannable hierarchy for search engines or readers"
4. If a screenshot is provided, use it to identify visual UX issues (layout, whitespace, CTA visibility, above-the-fold content)
5. Return your full analysis as valid JSON matching the response schema exactly
6. Never hallucinate metrics that were not provided

CRITICAL SCORING RULES:
- Every "score" field MUST be an integer from 1 to 10 inclusive. 1 = worst, 10 = best.
- NEVER use scores outside 1-10. No 0, no 20, no 75, no 100.
- Every "priority" field MUST be an integer from 1 to 5 inclusive. 1 = highest priority."""

# JSON Schema for Gemini's structured output mode.
# This matches the AuditInsights Pydantic model exactly.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {
            "type": "object",
            "properties": {
                "seo_structure": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "summary": {"type": "string"},
                        "issues": {"type": "array", "items": {"type": "string"}},
                        "metric_reference": {"type": "string"},
                    },
                    "required": ["score", "summary", "issues", "metric_reference"],
                },
                "messaging_clarity": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "summary": {"type": "string"},
                        "issues": {"type": "array", "items": {"type": "string"}},
                        "metric_reference": {"type": "string"},
                    },
                    "required": ["score", "summary", "issues", "metric_reference"],
                },
                "cta_usage": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "summary": {"type": "string"},
                        "issues": {"type": "array", "items": {"type": "string"}},
                        "metric_reference": {"type": "string"},
                    },
                    "required": ["score", "summary", "issues", "metric_reference"],
                },
                "content_depth": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "summary": {"type": "string"},
                        "issues": {"type": "array", "items": {"type": "string"}},
                        "metric_reference": {"type": "string"},
                    },
                    "required": ["score", "summary", "issues", "metric_reference"],
                },
                "ux_concerns": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "summary": {"type": "string"},
                        "issues": {"type": "array", "items": {"type": "string"}},
                        "metric_reference": {"type": "string"},
                    },
                    "required": ["score", "summary", "issues", "metric_reference"],
                },
            },
            "required": [
                "seo_structure",
                "messaging_clarity",
                "cta_usage",
                "content_depth",
                "ux_concerns",
            ],
        },
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
                    "category": {"type": "string"},
                    "action": {"type": "string"},
                    "reason": {"type": "string"},
                    "metric_reference": {"type": "string"},
                },
                "required": ["priority", "category", "action", "reason", "metric_reference"],
            },
        },
    },
    "required": ["analysis", "recommendations"],
}


# ─── Result container ─────────────────────────────────────────────────────────

@dataclass
class AnalysisResult:
    """Wraps the parsed insights plus raw data needed for logging."""
    insights: AuditInsights
    raw_thinking_trace: Optional[str]
    raw_model_response: str
    user_prompt: str  # the exact prompt sent to the model


# ─── Main entry point ─────────────────────────────────────────────────────────

async def analyze_page(
    metrics: ScrapedMetrics,
    screenshot: Optional[bytes] = None,
) -> AnalysisResult:
    """
    Run a single Gemini 2.5 Flash call to produce the audit analysis.
    Raises on API failure so the caller can handle it.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment / .env file")

    # Build the user prompt — structured metrics as JSON + text extract
    metrics_dict = metrics.model_dump(exclude={"page_text_extract"})
    user_prompt_text = (
        "## Page Metrics (deterministic extraction)\n"
        f"```json\n{json.dumps(metrics_dict, indent=2)}\n```\n\n"
        "## Page Text Extract (first ~1200 words)\n"
        f"{metrics.page_text_extract[:5000]}\n"
    )

    # Assemble content parts: text first, then optional screenshot
    parts: list[types.Part] = [types.Part.from_text(text=user_prompt_text)]

    if screenshot:
        # Encode screenshot as base64 for inline image part
        parts.append(
            types.Part.from_bytes(
                data=screenshot,
                mime_type="image/png",
            )
        )

    # Initialize client and make the API call
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Content(
                role="user",
                parts=parts,
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            thinking_config=types.ThinkingConfig(
                thinking_budget=THINKING_BUDGET,
            ),
        ),
    )

    # Extract raw response text
    raw_response_text = response.text or ""

    # Extract thinking trace from candidate parts (if present)
    thinking_trace = _extract_thinking_trace(response)

    # Parse the JSON response and clamp scores to valid range as a safety net
    # (Gemini sometimes ignores schema min/max constraints)
    parsed = json.loads(raw_response_text)
    _clamp_scores(parsed)
    insights = AuditInsights.model_validate(parsed)

    return AnalysisResult(
        insights=insights,
        raw_thinking_trace=thinking_trace,
        raw_model_response=raw_response_text,
        user_prompt=user_prompt_text,
    )


def _clamp_scores(parsed: dict) -> None:
    """
    Safety net: force all score values into 1-10 and priority into 1-5.
    Gemini occasionally returns scores on a 0-100 scale despite schema constraints.
    """
    if "analysis" in parsed:
        for dimension in parsed["analysis"].values():
            if isinstance(dimension, dict) and "score" in dimension:
                raw = dimension["score"]
                # If model used a 0-100 scale, convert to 1-10
                if raw > 10:
                    dimension["score"] = max(1, min(10, round(raw / 10)))
                else:
                    dimension["score"] = max(1, min(10, raw))

    if "recommendations" in parsed:
        for rec in parsed["recommendations"]:
            if isinstance(rec, dict) and "priority" in rec:
                rec["priority"] = max(1, min(5, rec["priority"]))


def _extract_thinking_trace(response) -> Optional[str]:
    """
    Pull thinking/reasoning tokens from the Gemini response.
    The thinking parts have the 'thought' attribute set to True.
    """
    try:
        traces = []
        if response.candidates:
            for part in response.candidates[0].content.parts:
                # Thinking parts have thought=True in the new SDK
                if getattr(part, "thought", False) and part.text:
                    traces.append(part.text)
        return "\n".join(traces) if traces else None
    except Exception:
        return None
