# AI Website Audit Tool v2

A local web application that scrapes any public webpage, extracts deterministic SEO/UX metrics, runs Gemini 2.5 Flash AI analysis, and supports follow-up conversation about the results.

---

## 1. Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     FRONTEND (index.html)                        │
│  URL Input → POST /audit → Render Results → Chat via POST /chat │
└──────────────┬───────────────────────────────┬───────────────────┘
               │ POST /audit                   │ POST /chat
               ▼                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI (main.py)                             │
│                                                                  │
│  /audit flow:                    /chat flow:                     │
│  1. Validate URL                 1. Look up audit context        │
│  2. scraper.scrape_page()        2. ai_analyzer.chat_followup()  │
│  3. logger.create_log_folder()   3. Append to chat history       │
│  4. logger.save_screenshot()     4. Return reply                 │
│  5. ai_analyzer.analyze_page()                                   │
│  6. logger.save_prompt_log()     In-memory _audit_store keeps    │
│  7. Store in _audit_store        metrics + insights + history    │
│  8. Return JSON                  for multi-turn conversation     │
└────────┬──────────────┬──────────────┬───────────────────────────┘
         │              │              │
         ▼              ▼              ▼
┌──────────────┐ ┌───────────────┐ ┌──────────────────────────┐
│ scraper.py   │ │ ai_analyzer.py│ │ logger.py                │
│              │ │               │ │                          │
│ • httpx      │ │ • analyze()   │ │ • Per-audit folder:      │
│ • Playwright │ │ • chat()      │ │   logs/{ts}_{domain}/    │
│   fallback   │ │ • Thinking    │ │     ├─ prompt_log.json   │
│ • BS4 parse  │ │   traces      │ │     ├─ scraped_metrics   │
│ • Screenshot │ │ • Score clamp │ │     └─ screenshot.png    │
└──────────────┘ └───────────────┘ └──────────────────────────┘
         │              │
         ▼              ▼
┌──────────────────────────────────────────────────────────────────┐
│                    models.py (Pydantic)                           │
│  ScrapedMetrics · AuditInsights · ChatRequest · ChatResponse     │
│  PromptLog · AuditResponse · AuditErrorResponse                  │
└──────────────────────────────────────────────────────────────────┘
```

**Key separation:** `scraper.py` has zero AI dependencies. `ai_analyzer.py` has zero scraping dependencies. They communicate exclusively through typed Pydantic models.

---

## 2. AI Design Decisions

### Why JSON output mode?
- Gemini's `response_mime_type: "application/json"` + `response_schema` guarantees parseable output matching our exact schema. No fragile regex extraction.
- Maps 1:1 to Pydantic models via `model_validate(json.loads(response.text))`.

### Why a thinking budget of 6000 tokens?
- The audit requires multi-dimensional reasoning across 5 areas, grounded in specific metrics. Thinking budget gives the model planning room.
- Captured and logged for full transparency into reasoning chains.

### Why the prompt is concise?
- Shorter system prompts = less noise for the model. Every instruction is a constraint.
- "Ruthlessly concise" framing produces punchier, more actionable outputs with cited numbers.
- Max limits (2 sentences for summaries, 4 issues per dimension) prevent verbose padding.

### Why score clamping?
- Gemini occasionally returns scores on a 0-100 scale despite schema constraints (minimum/maximum).
- Safety net: `_clamp_scores()` auto-converts (e.g., 75 → 8) before Pydantic validation.

### Why chat follow-ups?
- Single-shot audits leave users with "now what?" questions. Chat lets them drill into specific scores, ask for code fixes, or explore alternatives.
- Chat context includes full audit data (metrics + insights), enabling grounded answers.

---

## 3. Trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| **httpx + Playwright fallback** | Fast default (~1s), real-browser fallback for WAF-protected sites | Extra latency on 403 retry (~5s) |
| **Playwright screenshot** | Visual UX analysis by Gemini | ~3-5s latency + Chromium binary |
| **Single Gemini call** | Lower cost, simpler error handling | Less room for iterative refinement |
| **In-memory chat store** | Simple, no database needed | Lost on server restart |
| **1200-word text extract** | Keeps token usage reasonable | May miss deep-page content |
| **Score clamping** | Guarantees valid 1-10 range | Slight precision loss on conversion |

---

## 4. Prompt Logs

Every `/audit` call creates a folder in `logs/`:

```
logs/
├── 20260327_0130_books.toscrape.com/
│   ├── prompt_log.json      ← full AI audit trail
│   ├── scraped_metrics.json ← raw extracted data
│   └── screenshot.png       ← what the AI saw
├── 20260327_0135_stripe.com/
│   ├── prompt_log.json
│   ├── scraped_metrics.json
│   └── screenshot.png
└── ...
```

### prompt_log.json contains:

| Field | Description |
|---|---|
| `timestamp` | ISO 8601 UTC timestamp |
| `url` | The audited URL |
| `scraped_metrics` | Full serialized ScrapedMetrics |
| `system_prompt` | Exact system prompt sent to Gemini |
| `user_prompt` | Exact user message (metrics JSON + text extract) |
| `generation_config` | Model name, thinking budget, response MIME type |
| `raw_thinking_trace` | Gemini's internal reasoning tokens |
| `raw_model_response` | Raw JSON string before Pydantic parsing |
| `screenshot_saved` | Whether screenshot was captured |
| `screenshot_path` | File path to the saved screenshot |

---

## 5. What I'd Improve with More Time

1. **Streaming SSE** — Real-time progress: metrics appear as extracted, AI cards stream in
2. **Redis caching** — Skip re-scraping same URL within 10 minutes
3. **Differential re-audits** — Highlight changes between runs
4. **Lighthouse integration** — Core Web Vitals alongside custom metrics
5. **Multi-page crawl** — Audit up to N internal pages from a root URL
6. **Chat history persistence** — Save conversations to log folders
7. **PDF export** — Polished audit report for stakeholders

---

## 6. How to Run

### Prerequisites
- Python 3.10+
- Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Setup

```bash
cd audit_tool
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
playwright install chromium

# Set your API key (no quotes around the key)
echo GEMINI_API_KEY=your_actual_key > .env

uvicorn main:app --reload --port 8000
```

### Usage
1. Open `http://localhost:8000`
2. Enter a URL → click **Run Audit**
3. View metrics, AI analysis cards, and recommendations
4. Use the **chat panel** to ask follow-up questions about the results

### API Endpoints

```bash
# Run audit
curl -X POST http://localhost:8000/audit \
  -H "Content-Type: application/json" \
  -d '{"url": "https://books.toscrape.com"}'

# Chat follow-up
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How can I improve the SEO score?", "audit_url": "https://books.toscrape.com"}'
```
