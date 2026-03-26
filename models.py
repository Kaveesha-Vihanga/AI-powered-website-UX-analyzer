"""
models.py — Pydantic models for the Website Audit Tool v2.

All typed data structures used across modules:
- ScrapedMetrics / ScrapedError: scraper output
- AuditInsights: parsed AI analysis
- ChatRequest / ChatResponse: follow-up conversation
- PromptLog: full audit trail for prompt logging
- API request/response shapes
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# ─── Scraper output models ───────────────────────────────────────────────────

class HeadingCounts(BaseModel):
    h1: int = 0
    h2: int = 0
    h3: int = 0


class CTADetail(BaseModel):
    """Breakdown of CTA (Call-To-Action) elements found on the page."""
    total: int = 0
    weak: list[str] = Field(default_factory=list)
    strong: list[str] = Field(default_factory=list)
    neutral: list[str] = Field(default_factory=list)


class LinkCounts(BaseModel):
    internal: int = 0
    external: int = 0


class ImageStats(BaseModel):
    total: int = 0
    missing_alt: int = 0
    missing_alt_percent: float = 0.0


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
    page_text_extract: str = ""


class ScrapedError(BaseModel):
    """Returned when the scraper cannot fetch or parse the page."""
    url: str
    status_code: int
    message: str


# ─── AI output models ────────────────────────────────────────────────────────

class DimensionAnalysis(BaseModel):
    """Analysis of a single audit dimension."""
    score: int = Field(ge=1, le=10)
    summary: str        # 1-2 concise sentences
    issues: list[str]   # each issue = 1 short sentence with a cited number
    metric_reference: str


class AnalysisBlock(BaseModel):
    """All five audit dimensions."""
    seo_structure: DimensionAnalysis
    messaging_clarity: DimensionAnalysis
    cta_usage: DimensionAnalysis
    content_depth: DimensionAnalysis
    ux_concerns: DimensionAnalysis


class Recommendation(BaseModel):
    priority: int = Field(ge=1, le=5)
    category: str
    action: str      # 1 clear action sentence
    reason: str      # 1 sentence why, citing a number
    metric_reference: str


class AuditInsights(BaseModel):
    """Full AI analysis output."""
    analysis: AnalysisBlock
    recommendations: list[Recommendation]


# ─── Chat models ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """User follow-up question about an audit result."""
    message: str
    audit_url: str  # which audit this chat refers to


class ChatResponse(BaseModel):
    """AI response to a follow-up question."""
    reply: str
    thinking_trace: Optional[str] = None


# ─── API models ──────────────────────────────────────────────────────────────

class AuditRequest(BaseModel):
    url: str


class AuditResponse(BaseModel):
    status: str = "success"
    url: str
    scraped_metrics: ScrapedMetrics
    ai_insights: AuditInsights
    screenshot_used: bool = False
    log_id: str = ""  # identifier for the log folder


class AuditErrorResponse(BaseModel):
    status: str = "error"
    url: str
    code: int
    message: str


class AuditPartialResponse(BaseModel):
    status: str = "partial"
    url: str
    scraped_metrics: ScrapedMetrics
    ai_error: str
    screenshot_used: bool = False


# ─── Prompt log model ────────────────────────────────────────────────────────

class PromptLog(BaseModel):
    """Full audit trail saved for every /audit call."""
    timestamp: str
    url: str
    scraped_metrics: dict
    system_prompt: str
    user_prompt: str
    generation_config: dict
    raw_thinking_trace: Optional[str] = None
    raw_model_response: Optional[str] = None
    screenshot_saved: bool = False
    screenshot_path: Optional[str] = None
