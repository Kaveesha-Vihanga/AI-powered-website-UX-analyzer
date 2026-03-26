"""
models.py — Pydantic models for the Website Audit Tool.

Defines all typed data structures used across modules:
- ScrapedMetrics / ScrapedError: output from scraper
- AuditInsights: parsed AI analysis output
- AuditRequest / AuditResponse: API request/response shapes
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, HttpUrl


# ─── Scraper output models ───────────────────────────────────────────────────

class HeadingCounts(BaseModel):
    h1: int = 0
    h2: int = 0
    h3: int = 0


class CTADetail(BaseModel):
    """Breakdown of CTA (Call-To-Action) elements found on the page."""
    total: int = 0
    weak: list[str] = Field(default_factory=list)      # e.g. "click here", "learn more"
    strong: list[str] = Field(default_factory=list)     # e.g. "start free trial", "book a demo"
    neutral: list[str] = Field(default_factory=list)    # everything else


class LinkCounts(BaseModel):
    internal: int = 0
    external: int = 0


class ImageStats(BaseModel):
    total: int = 0
    missing_alt: int = 0
    missing_alt_percent: float = 0.0  # 0–100 scale, zero-safe


class MetaInfo(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None


class ScrapedMetrics(BaseModel):
    """All deterministic metrics extracted from a single webpage."""
    url: str
    status_code: int
    word_count: int = 0
    headings: HeadingCounts = Field(default_factory=HeadingCounts)
    cta: CTADetail = Field(default_factory=CTADetail)
    links: LinkCounts = Field(default_factory=LinkCounts)
    images: ImageStats = Field(default_factory=ImageStats)
    meta: MetaInfo = Field(default_factory=MetaInfo)
    page_text_extract: str = ""  # first ~1200 words of visible body text


class ScrapedError(BaseModel):
    """Returned when the scraper cannot fetch or parse the page."""
    url: str
    status_code: int
    message: str


# ─── AI output models ────────────────────────────────────────────────────────

class DimensionAnalysis(BaseModel):
    """Analysis of a single audit dimension (SEO, Messaging, etc.)."""
    score: int = Field(ge=1, le=10)
    summary: str
    issues: list[str]
    metric_reference: str  # must cite actual numbers from scraped metrics


class AnalysisBlock(BaseModel):
    """All five audit dimensions grouped together."""
    seo_structure: DimensionAnalysis
    messaging_clarity: DimensionAnalysis
    cta_usage: DimensionAnalysis
    content_depth: DimensionAnalysis
    ux_concerns: DimensionAnalysis


class Recommendation(BaseModel):
    priority: int = Field(ge=1, le=5)
    category: str  # "SEO" | "Conversion" | "Clarity" | "UX" | "Accessibility"
    action: str
    reason: str
    metric_reference: str


class AuditInsights(BaseModel):
    """Full AI analysis output — parsed from Gemini structured JSON."""
    analysis: AnalysisBlock
    recommendations: list[Recommendation]  # 3-5 items


# ─── API models ──────────────────────────────────────────────────────────────

class AuditRequest(BaseModel):
    url: str  # validated more strictly in main.py


class AuditResponse(BaseModel):
    """Successful audit response."""
    status: str = "success"
    url: str
    scraped_metrics: ScrapedMetrics
    ai_insights: AuditInsights
    screenshot_used: bool = False


class AuditErrorResponse(BaseModel):
    """Returned when scraping itself fails."""
    status: str = "error"
    url: str
    code: int
    message: str


class AuditPartialResponse(BaseModel):
    """Returned when scraping succeeds but AI analysis fails."""
    status: str = "partial"
    url: str
    scraped_metrics: ScrapedMetrics
    ai_error: str
    screenshot_used: bool = False


# ─── Prompt log model (used by logger.py) ────────────────────────────────────

class PromptLog(BaseModel):
    """Everything we want to persist for each /audit call."""
    timestamp: str
    url: str
    scraped_metrics: dict          # full serialised ScrapedMetrics
    system_prompt: str
    user_prompt: str
    generation_config: dict        # model name, thinking budget, etc.
    raw_thinking_trace: Optional[str] = None
    raw_model_response: Optional[str] = None
