"""
scraper.py — All scraping/extraction logic. Zero AI dependencies.

v2 changes:
- Returns screenshot bytes (caller decides where to save)
- Playwright fallback when httpx gets 403
- Realistic browser headers
- Safer hidden-element stripping
"""

from __future__ import annotations

import re
from typing import Optional, Union
from urllib.parse import urlparse, urljoin

import httpx
from bs4 import BeautifulSoup

from models import (
    ScrapedMetrics, ScrapedError,
    HeadingCounts, CTADetail, LinkCounts, ImageStats, MetaInfo,
)

# ─── Constants ────────────────────────────────────────────────────────────────

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BROWSER_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Cache-Control": "no-cache",
    "Sec-Ch-Ua": '"Chromium";v="131", "Google Chrome";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}

HTTPX_TIMEOUT = 15.0

# CTA detection patterns
CTA_LINK_PATTERNS = re.compile(
    r"\b(get started|book|buy|sign up|try|start|request|schedule|contact|"
    r"register|subscribe|download|join|order|enroll|apply|claim|reserve)\b",
    re.IGNORECASE,
)

WEAK_CTA_TEXTS = {
    "click here", "here", "learn more", "read more", "submit", "go",
    "more", "see more", "view more", "details", "info", "continue",
}


# ─── Main entry point ────────────────────────────────────────────────────────

async def scrape_page(url: str) -> tuple[Union[ScrapedMetrics, ScrapedError], Optional[bytes]]:
    """
    Fetch, screenshot, and parse a URL.
    Returns (metrics_or_error, screenshot_bytes_or_None).
    """
    # Step 1 — Fetch HTML (httpx first, Playwright fallback on 403)
    html, status_code, error_msg = await _fetch_html(url)

    # If httpx got 403, try Playwright as fallback (real browser bypasses basic WAFs)
    if status_code == 403:
        html_pw, status_pw, error_pw = await _fetch_html_playwright(url)
        if error_pw is None and html_pw:
            html, status_code, error_msg = html_pw, status_pw, None

    if error_msg is not None:
        return ScrapedError(url=url, status_code=status_code, message=error_msg), None

    # Step 2 — Take screenshot (best-effort)
    screenshot_bytes = await _take_screenshot(url)

    # Step 3 — Parse metrics from HTML
    metrics = _parse_metrics(url, status_code, html)

    return metrics, screenshot_bytes


# ─── HTML fetcher (httpx) ─────────────────────────────────────────────────────

async def _fetch_html(url: str) -> tuple[Optional[str], int, Optional[str]]:
    """Fast fetch via httpx. Returns (html, status_code, error_or_None)."""
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=HTTPX_TIMEOUT,
            headers=BROWSER_HEADERS,
        ) as client:
            resp = await client.get(url)

        if resp.status_code == 403:
            return None, 403, "Access denied (HTTP 403). The site may block automated requests."
        if resp.status_code == 404:
            return None, 404, "Page not found (HTTP 404)."
        if resp.status_code == 429:
            return None, 429, "Rate-limited (HTTP 429). Try again later."
        if resp.status_code >= 400:
            return None, resp.status_code, f"HTTP error {resp.status_code}."

        return resp.text, resp.status_code, None

    except httpx.TimeoutException:
        return None, 0, f"Request timed out after {HTTPX_TIMEOUT}s."
    except httpx.ConnectError:
        return None, 0, "Could not connect to the server. Check the URL."
    except Exception as exc:
        return None, 0, f"Unexpected fetch error: {str(exc)}"


# ─── HTML fetcher (Playwright fallback) ───────────────────────────────────────

async def _fetch_html_playwright(url: str) -> tuple[Optional[str], int, Optional[str]]:
    """Fallback: use a real headless browser to get past 403 blocks."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            response = await page.goto(url, wait_until="domcontentloaded", timeout=20_000)
            await page.wait_for_timeout(2000)
            html = await page.content()
            status = response.status if response else 200
            await browser.close()
            return html, status, None
    except Exception as exc:
        return None, 0, f"Playwright fallback failed: {str(exc)}"


# ─── Playwright screenshot ────────────────────────────────────────────────────

async def _take_screenshot(url: str) -> Optional[bytes]:
    """Capture a 1280x800 viewport screenshot as PNG bytes."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            await page.goto(url, wait_until="domcontentloaded", timeout=20_000)
            await page.wait_for_timeout(2000)
            screenshot = await page.screenshot(type="png")
            await browser.close()
            print(f"[SCREENSHOT] Captured {len(screenshot)} bytes for {url}")
            return screenshot
    except Exception as exc:
        print(f"[SCREENSHOT] Failed for {url}: {exc}")
        return None


# ─── HTML parser ──────────────────────────────────────────────────────────────

def _parse_metrics(url: str, status_code: int, html: str) -> ScrapedMetrics:
    """Extract all deterministic metrics from raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    clean_soup = _strip_invisible(soup)

    body_text = clean_soup.get_text(separator=" ", strip=True)
    words = body_text.split()

    return ScrapedMetrics(
        url=url,
        status_code=status_code,
        word_count=len(words),
        headings=_count_headings(soup),
        cta=_extract_ctas(soup),
        links=_count_links(url, soup),
        images=_count_images(soup),
        meta=_extract_meta(soup),
        page_text_extract=" ".join(words[:1200]),
    )


def _strip_invisible(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove scripts, styles, and hidden elements from a copy of the soup."""
    clean = BeautifulSoup(str(soup), "lxml")

    for tag in clean.find_all(["script", "style", "noscript"]):
        tag.decompose()

    # Collect hidden tags first, THEN decompose to avoid iterator corruption
    hidden_tags = []
    for tag in clean.find_all(True):
        try:
            style = tag.get("style") or ""
            if isinstance(style, str):
                style_lower = style.lower().replace(" ", "")
                if "display:none" in style_lower or "visibility:hidden" in style_lower:
                    hidden_tags.append(tag)
        except Exception:
            continue
    for tag in hidden_tags:
        try:
            tag.decompose()
        except Exception:
            pass

    return clean


def _count_headings(soup: BeautifulSoup) -> HeadingCounts:
    return HeadingCounts(
        h1=len(soup.find_all("h1")),
        h2=len(soup.find_all("h2")),
        h3=len(soup.find_all("h3")),
    )


def _extract_ctas(soup: BeautifulSoup) -> CTADetail:
    """Find and classify CTAs from buttons and action-oriented links."""
    cta_texts: list[str] = []

    for btn in soup.find_all("button"):
        text = btn.get_text(strip=True)
        if text:
            cta_texts.append(text)

    cta_class_keywords = {"btn", "button", "cta", "action"}
    for a_tag in soup.find_all("a"):
        classes = " ".join(a_tag.get("class", [])).lower()
        text = a_tag.get_text(strip=True)
        href = a_tag.get("href", "")

        is_cta_class = any(kw in classes for kw in cta_class_keywords)
        is_cta_text = bool(CTA_LINK_PATTERNS.search(text)) if text else False
        is_cta_href = bool(CTA_LINK_PATTERNS.search(href)) if href else False

        if is_cta_class or is_cta_text or is_cta_href:
            if text:
                cta_texts.append(text)

    weak, strong, neutral = [], [], []
    for text in cta_texts:
        lower = text.lower().strip()
        if lower in WEAK_CTA_TEXTS:
            weak.append(text)
        elif len(lower.split()) >= 2:
            strong.append(text)
        else:
            neutral.append(text)

    return CTADetail(total=len(cta_texts), weak=weak, strong=strong, neutral=neutral)


def _count_links(page_url: str, soup: BeautifulSoup) -> LinkCounts:
    parsed_base = urlparse(page_url)
    base_domain = parsed_base.netloc.lower()
    internal = external = 0

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        full_url = urljoin(page_url, href)
        link_domain = urlparse(full_url).netloc.lower()
        if link_domain == base_domain or link_domain == "":
            internal += 1
        else:
            external += 1

    return LinkCounts(internal=internal, external=external)


def _count_images(soup: BeautifulSoup) -> ImageStats:
    imgs = soup.find_all("img")
    total = len(imgs)
    missing = sum(1 for img in imgs if not img.get("alt", "").strip())
    pct = (missing / total * 100) if total > 0 else 0.0
    return ImageStats(total=total, missing_alt=missing, missing_alt_percent=round(pct, 1))


def _extract_meta(soup: BeautifulSoup) -> MetaInfo:
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    desc = None
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        desc = meta_desc["content"].strip()
    else:
        og_desc = soup.find("meta", attrs={"property": "og:description"})
        if og_desc and og_desc.get("content"):
            desc = og_desc["content"].strip()

    return MetaInfo(title=title, description=desc)
