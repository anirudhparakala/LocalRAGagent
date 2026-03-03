# Fetch Reliability — Problem Analysis and Fix Roadmap

## What is failing and why

The ingest pipeline fetches URLs using a plain `httpx.GET` with no custom headers.
By default `httpx` sends a `User-Agent` of `python-httpx/0.x.x`.
Every major content site recognises that string as an automated bot and reacts accordingly.

This is the single root cause behind most degraded or failed sources in production.

### Two ways a blocked request shows up in the pipeline

**Type A — Pre-content block**
The server returns 4xx/5xx, or drops the TCP connection entirely.
The pipeline records `fetch_http_error` or `fetch_connection_error`.
These are visible and easy to diagnose.

**Type B — Fake-200 challenge page**
The server returns HTTP 200 but the body is a Cloudflare interstitial,
a "please enable JavaScript" page, or a rate-limit notice with 50 words of text.
The pipeline accepts the 200, passes the bytes to the HTML rescue ladder,
extracts fewer than `viable_min_chars` characters, and records `viability_failed`.
This looks like a parse failure but the real cause is the fetcher receiving garbage bytes.

### Which sites are affected

| Site type | Failure mode | Root cause |
|---|---|---|
| Wikipedia | Type A (403/429) or Type B | Bot UA blocked; concurrent requests trigger rate limit |
| arXiv HTML | Type A (429) under load | Rate limit without delay between requests |
| Cloudflare-protected blogs | Type B | Challenge page served to non-browser UA |
| Python docs / GitHub Pages | Usually passes | Lenient servers |
| httpbin.org (test URLs) | Type A (`fetch_connection_error`) | Machine-level DNS/firewall block — correct pipeline behaviour |

### Why the Playwright rescue step does not save Type B cases

The HTML rescue ladder steps 3–5 re-fetch the URL using a headless browser (Playwright),
which would bypass JavaScript challenges.
However, step 3 only fires when the SPA detector (`spa_detect.py`) decides the page
looks like a single-page app.
A Cloudflare interstitial does not look like an SPA — it has almost no text — so the
detector does not trigger and Playwright is never used.

---

## Fix roadmap

### Fix 1 — Browser-like headers in the fetcher

**File**: `src/rag/ingest/fetcher.py`
**Effort**: ~1 hour
**Risk**: Low — purely additive change to outgoing request headers

**What to do**: Add a `headers` dict to every `httpx.Client.get()` call that includes:
- `User-Agent` — a recent Chrome or Firefox string (not rotated; one stable string is enough)
- `Accept` — `text/html,application/xhtml+xml,...`
- `Accept-Language` — `en-US,en;q=0.9`
- `Accept-Encoding` — `gzip, deflate, br`

**What this recovers**: Wikipedia, arXiv HTML, Python docs, most normal blogs and academic
paper sites. Estimated improvement: 70–80% reduction in avoidable fetch failures.

**What it does not fix**: Sites using real bot detection (TLS fingerprinting, Cloudflare
managed challenge). Those require a headless browser at the fetch stage, not just headers.

---

### Fix 2 — Per-domain rate limiting in the orchestrator

**File**: `src/rag/ingest/orchestrator.py`
**Effort**: ~half a day
**Risk**: Low — slows ingest slightly for same-domain batches, no correctness risk

**What to do**: Before dispatching a fetch for a URL, check how recently another URL
from the same domain was fetched. If it was fetched within the last N seconds, wait.
A default of 1–2 seconds between same-domain requests is enough to stay under Wikipedia's
and arXiv's rate limits.

The domain is already stored on the `source` row — the orchestrator can use that.

**What this recovers**: Wikipedia HTTP 429 under concurrent load (6 Wikipedia URLs
currently hit in parallel with fetch concurrency = 3). arXiv 429s under the same pattern.

**What it does not fix**: Sites that block on UA regardless of rate.

---

### Fix 3 — Official API routing for known structured sources

**File**: new module `src/rag/ingest/api_fetcher.py`, plus routing logic in `pipeline.py`
**Effort**: 1–2 days
**Risk**: Medium — adds a new code path and new response format handling

**What to do**: Add a URL-routing layer before `basic_fetch`. If the URL matches a known
domain with a public API, call the API instead of scraping the HTML page.

Priority domains and their APIs:

| Domain | API | Returns |
|---|---|---|
| `en.wikipedia.org/wiki/*` | MediaWiki REST API `/api/rest_v1/page/summary/{title}` | JSON: title, extract, description |
| `en.wikipedia.org/wiki/*` | MediaWiki action API `action=query&prop=extracts` | JSON: full article text |
| `arxiv.org/abs/*` | arXiv API `export.arxiv.org/api/query?id_list=` | XML: title, authors, abstract |
| `arxiv.org/pdf/*.pdf` | Keep as direct PDF fetch | Binary PDF |

**What this recovers**: Wikipedia and arXiv reliability rises to near-100%. API responses
also carry clean structured metadata (authors, dates, abstracts) that the current HTML
scrape path does not reliably extract.

**What it does not fix**: Unknown domains — those still need Fixes 1 and 2.

---

## Recommended sequence

1. **Fix 1 first.** One change, highest return, unblocks most of the test suite and
   production URLs in a single diff.

2. **Fix 2 second.** Small follow-on change. Makes Fix 1 durable under concurrent
   same-domain ingestion.

3. **Fix 3 only if** Wikipedia/arXiv data quality matters beyond just "did it ingest."
   API responses give cleaner text and structured metadata. Treat this as a separate
   checkpoint.

---

## What this does not address

- Sites behind Cloudflare Managed Challenge (requires a real browser TLS fingerprint —
  `httpx` cannot fake this without a MITM proxy).
- Sites that require login or a subscription.
- Sites that serve content only after user interaction (scroll-triggered lazy load, etc.).
  For these, the Playwright rendered fetch path (rescue ladder steps 3–5) is the right
  long-term answer, but it requires Playwright to be installed and the SPA detector
  to fire reliably — a separate tuning problem.
