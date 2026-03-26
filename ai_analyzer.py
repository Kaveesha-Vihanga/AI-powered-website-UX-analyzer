"""
ai_analyzer.py — All Gemini AI logic. Zero scraping dependencies.

v2 changes:
- Optimized system prompt for shorter, punchier outputs
- Added chat_followup() for conversational follow-ups
- Score clamping safety net
- Captures thinking traces for prompt logs
"""

from __future__ import annotations

import json
import os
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

SYSTEM_PROMPT = """\
You are a ruthlessly concise web audit expert. You specialize in SEO, conversion optimization, and UX critique.

INPUTS: Structured page metrics (JSON) + text extract + optional screenshot.

RULES:
- Score each dimension 1-10. 1=terrible, 10=flawless. NO scores outside 1-10.
- Every insight MUST cite a specific number from the metrics. No vague claims.
- Summaries: max 2 sentences. Be direct, not diplomatic.
- Issues: each issue = 1 punchy sentence citing a metric. Max 4 issues per dimension.
- Recommendations: 3-5 items. Each action = 1 imperative sentence. Each reason = 1 sentence with a number.
- Priority 1-5. 1=fix immediately, 5=nice-to-have.
- If screenshot provided, call out specific visual problems (layout, CTA visibility, fold content).
- Never hallucinate metrics not in the input. Never pad with generic advice."""

# ─── Response schema with enforced ranges ─────────────────────────────────────

def _dimension_schema():
    return {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 10},
            "summary": {"type": "string"},
            "issues": {"type": "array", "items": {"type": "string"}},
            "metric_reference": {"type": "string"},
        },
        "required": ["score", "summary", "issues", "metric_reference"],
    }

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {
            "type": "object",
            "properties": {
                "seo_structure": _dimension_schema(),
                "messaging_clarity": _dimension_schema(),
                "cta_usage": _dimension_schema(),
                "content_depth": _dimension_schema(),
                "ux_concerns": _dimension_schema(),
            },
            "required": ["seo_structure", "messaging_clarity", "cta_usage", "content_depth", "ux_concerns"],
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
    insights: AuditInsights
    raw_thinking_trace: Optional[str]
    raw_model_response: str
    user_prompt: str


# ─── Audit analysis ──────────────────────────────────────────────────────────

async def analyze_page(
    metrics: ScrapedMetrics,
    screenshot: Optional[bytes] = None,
) -> AnalysisResult:
    """Single Gemini call to produce the audit analysis."""
    client = _get_client()

    # Build user prompt
    metrics_dict = metrics.model_dump(exclude={"page_text_extract"})
    user_prompt_text = (
        "## Page Metrics\n"
        f"```json\n{json.dumps(metrics_dict, indent=2)}\n```\n\n"
        "## Page Text (first ~1200 words)\n"
        f"{metrics.page_text_extract[:5000]}\n"
    )

    # Assemble parts: text + optional screenshot
    parts: list[types.Part] = [types.Part.from_text(text=user_prompt_text)]
    if screenshot:
        parts.append(types.Part.from_bytes(data=screenshot, mime_type="image/png"))

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
        ),
    )

    raw_response_text = response.text or ""
    thinking_trace = _extract_thinking_trace(response)

    # Parse with score clamping safety net
    parsed = json.loads(raw_response_text)
    _clamp_scores(parsed)
    insights = AuditInsights.model_validate(parsed)

    return AnalysisResult(
        insights=insights,
        raw_thinking_trace=thinking_trace,
        raw_model_response=raw_response_text,
        user_prompt=user_prompt_text,
    )


# ─── Chat follow-up ──────────────────────────────────────────────────────────

async def chat_followup(
    message: str,
    audit_context: dict,
    chat_history: list[dict],
) -> tuple[str, Optional[str]]:
    """
    Handle a follow-up question about an audit result.
    
    Args:
        message: The user's question
        audit_context: The full audit result (metrics + AI insights) as dict
        chat_history: Previous chat messages [{"role": "user"/"model", "text": "..."}]
    
    Returns:
        (reply_text, thinking_trace)
    """
    client = _get_client()

    chat_system = (
        "You are a web audit assistant. The user just ran a website audit.\n\n"
        "RULES:\n"
        "- ONLY answer questions related to this audit, the webpage, SEO, UX, CTAs, content, or web optimization.\n"
        "- If the user asks something unrelated (weather, coding help, general chat), reply: "
        "'I can only help with questions about this website audit.'\n"
        "- Keep answers SHORT: max 3-5 bullet points. No essays.\n"
        "- Each bullet = 1 clear action + 1 specific number from the data.\n"
        "- Use plain language. No markdown headers, no bold, no numbered sub-lists.\n"
        "- Format: bullet points with a dash (-) only.\n"
        "- If user asks 'how to fix', give the exact fix, not theory.\n\n"
        f"## Audit Data\n```json\n{json.dumps(audit_context, indent=2)}\n```"
    )

    # Build conversation contents
    contents = []
    for msg in chat_history:
        contents.append(types.Content(
            role=msg["role"],
            parts=[types.Part.from_text(text=msg["text"])],
        ))
    # Add current message
    contents.append(types.Content(
        role="user",
        parts=[types.Part.from_text(text=message)],
    ))

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=chat_system,
            thinking_config=types.ThinkingConfig(thinking_budget=2000),
        ),
    )

    reply = response.text or "I couldn't generate a response. Please try rephrasing."
    thinking_trace = _extract_thinking_trace(response)

    return reply, thinking_trace


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in environment / .env file")
    return genai.Client(api_key=api_key)


def _clamp_scores(parsed: dict) -> None:
    """Force scores into 1-10 and priority into 1-5 as a safety net."""
    if "analysis" in parsed:
        for dimension in parsed["analysis"].values():
            if isinstance(dimension, dict) and "score" in dimension:
                raw = dimension["score"]
                if raw > 10:
                    dimension["score"] = max(1, min(10, round(raw / 10)))
                else:
                    dimension["score"] = max(1, min(10, raw))

    if "recommendations" in parsed:
        for rec in parsed["recommendations"]:
            if isinstance(rec, dict) and "priority" in rec:
                rec["priority"] = max(1, min(5, rec["priority"]))


def _extract_thinking_trace(response) -> Optional[str]:
    """Pull thinking/reasoning tokens from Gemini response."""
    try:
        traces = []
        if response.candidates:
            for part in response.candidates[0].content.parts:
                if getattr(part, "thought", False) and part.text:
                    traces.append(part.text)
        return "\n".join(traces) if traces else None
    except Exception:
        return None
