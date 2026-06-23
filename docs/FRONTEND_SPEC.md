# Frontend SPA Spec — React + Vite + Tailwind

Spec status: **APPROVED** (2026-04-20); patched 2026-04-21 (round 1); patched 2026-04-21 (round 2)
Decisions: single Name field with auto-derived slug preview for CKB creation.
Patches applied (round 1): `postFormData` in client.ts; correct `CitationEntry` fields (no score/text_preview); correct `build_status` badge values; SSE buffer accumulation; FileUploadZone serialization mechanism; error handling table; Tailwind v3 + React 18 version pins.
Patches applied (round 2): `Message` interface added to `types.ts`; `JobBanner` `clearInterval` cleanup specified; `sources_total > 0` guard on progress bar; `FileUploadZone` error path defined (inline error, file dropped); source delete has no confirmation dialog (explicitly stated); `Chat.tsx` `useEffect` cleanup uses raw `fetch` for fire-and-forget session delete (not `del()`); `Chat.tsx` try/catch covers both HTTP errors and network `TypeError`; `isError: false` added to `sendMessage` step 2 placeholder; `GET /api/ckbs/:id` added to API reference table.
Patches applied (round 3): `API_BASE` exported from `client.ts` and imported by `sse.ts` + `Chat.tsx` (prevents `VITE_API_BASE_URL` override silently not applying to SSE calls); `tailwind.config.js` `content` array specified with `./index.html` + `./src/**/*.{ts,tsx}` (without this Tailwind v3 purges all classes and the UI is unstyled).

---

## Tech Stack

- Vite `^5.4.0` + React `^18.3.0` + TypeScript `^5.5.0`
- Tailwind CSS `^3.4.0` (v3 — do NOT use v4; config format is incompatible)
- PostCSS `^8`
- React Router v6 `^6.26.0` (`/`, `/ckb/:id`, `/ckb/:id/chat`)
- No auth, single-user local app
- API base: `http://localhost:8000` (override via `VITE_API_BASE_URL`)
- CORS origins already registered on backend: `localhost:5173`

---

## Design System

Dark mode only. Monochromatic — black, grey, white. Color appears only as status signals (green = ok/success, red = error/failed, amber = in-progress/warning). No accent color anywhere else.

**Backgrounds**: page = `bg-zinc-950`, cards/panels/inputs = `bg-zinc-900`, modals/raised surfaces = `bg-zinc-800`.

**Borders**: `border-zinc-800` for cards and inputs at rest. `border-zinc-700` on hover or focus.

**Text**: primary = `text-white`, secondary/muted = `text-zinc-400`, labels = `text-zinc-500 text-xs uppercase tracking-widest`.

**Primary button** (Create, Send, confirm): `bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors`. **Ghost button** (Cancel, secondary): `border border-zinc-700 text-zinc-300 hover:bg-zinc-800 px-4 py-2 rounded-md transition-colors`. **Danger button** (Delete): `text-red-400 border border-red-400/20 hover:bg-red-400/10 px-4 py-2 rounded-md transition-colors`. Disabled: add `opacity-40 cursor-not-allowed pointer-events-none`.

**Inputs**: `bg-zinc-900 border border-zinc-800 text-white placeholder-zinc-600 rounded-md px-3 py-2 focus:outline-none focus:ring-1 focus:ring-white/30 focus:border-zinc-600 transition-colors`.

**Status badges**: small pill `text-xs font-medium px-2 py-0.5 rounded-full` with transparent-tint background. `text-emerald-400 bg-emerald-400/10` (ready/done), `text-red-400 bg-red-400/10` (failed), `text-amber-400 bg-amber-400/10` (building/degraded/running), `text-zinc-400 bg-zinc-400/10` (pending/fetching/other).

**Chat bubbles**: user = right-aligned `bg-zinc-800 border border-zinc-700 text-white rounded-2xl rounded-tr-sm px-4 py-3 max-w-[75%]`. Assistant = left-aligned `bg-zinc-900 border border-zinc-800 text-zinc-100 rounded-2xl rounded-tl-sm px-4 py-3 max-w-[75%]`. Error bubble adds `border-red-400/30 text-red-400`. Not-found bubble: `text-zinc-500`.

**No**: shadows, gradients, animations beyond `transition-colors`, `animate-pulse` (streaming cursor), `animate-spin` (spinner). Spinner: `w-4 h-4 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin`.

**Global base** in `index.css`: `body { @apply bg-zinc-950 text-white; }` — prevents white flash before React hydrates.

---

## Checkpoints

| CP | Scope |
|---|---|
| FE-01 | Scaffold: Vite + React + TS + Tailwind + React Router, `VITE_API_BASE_URL`, api client module, navbar with health dot |
| FE-02 | Home page: CKB grid, create modal (slug preview), delete confirmation |
| FE-03 | CKB Detail — Sources tab: source list, URL ingest, file upload, job progress banner |
| FE-04 | CKB Detail — Settings tab (name display); "Open Chat" button |
| FE-05 | Chat page: session lifecycle, SSE streaming, citation panel, not-found styling, turn history |

---

## FE-01 — Scaffold

**Goal**: Runnable Vite app with routing, Tailwind, API client module, and navbar health dot.

**Files / modules**:
- `frontend/` — project root (`package.json`, `vite.config.ts`, `tsconfig.json`, `tailwind.config.js`, `postcss.config.js`)
- `frontend/src/main.tsx` — React root, `<BrowserRouter>`
- `frontend/src/App.tsx` — `<Routes>` with `/`, `/ckb/:id`, `/ckb/:id/chat`
- `frontend/src/api/client.ts` — typed fetch wrapper; reads `import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"` and exports it as `API_BASE` (a named export used by `sse.ts` and `Chat.tsx`); exports `get`, `post`, `del`, `postFormData`. The `postFormData<T>(path, formData: FormData): Promise<T>` variant sends the body as multipart with no `Content-Type` header (browser sets the boundary automatically); used by `FileUploadZone`. All other calls use `post` with `Content-Type: application/json`.
  ```typescript
  export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
  ```
- `frontend/src/api/types.ts` — TypeScript interfaces mirroring backend models:
  ```typescript
  interface CKBSummary {
    ckb_id: string;
    name: string;
    created_at: string;
    build_status: "building" | "ready" | "failed" | "pending";
    source_count: number;
    chunk_count: number;
  }

  interface Message {
    role: "user" | "assistant";
    text: string;
    citations: CitationEntry[];
    not_found: boolean;
    isStreaming: boolean;
    isError: boolean;
  }

  interface SourceRecord {
    source_id: string;
    url_original: string;
    url_final: string | null;
    status: string;
    chunk_count: number;
    quality_tier: string | null;
    fetched_at: string | null;
    error_reason: string | null;
  }

  interface JobStatus {
    job_id: string;
    ckb_id: string;
    status: "queued" | "running" | "done" | "failed";
    created_at: string;
    completed_at: string | null;
    sources_total: number;
    sources_done: number;
    sources_failed: number;
    error: string | null;
    result: Record<string, unknown> | null;  // IngestResult as dict when done, else null
  }

  interface SessionInfo {
    session_id: string;
    ckb_ids: string[];
    answer_mode: string;
    turn_count: number;
    created_at: string;
    last_updated_at: string;
  }

  interface TurnRecord {
    turn_number: number;
    query: string;    // mapped from turn_trace.raw_query
    answer: string;   // mapped from turn_trace.final_answer_text
    created_at: string;
  }

  interface CitationEntry {
    citation_id: string;  // e.g. "D1.C1" — matches [D#.C#] markers in answer text
    chunk_id: string;
    doc_id: string;
    // no score, no text_preview — these fields do not exist on the backend CitationEntry dataclass
  }

  interface HealthResponse {
    status: "ok" | "degraded";
    qdrant: boolean;
    ollama_embed: boolean;
    ollama_generate: boolean;
    checks: Record<string, unknown>;
  }
  ```
- `frontend/src/components/Navbar.tsx` — top bar with app title and health indicator dot (green = ok, amber = degraded, grey = loading); polls `GET /api/health` once on mount. **Known limitation**: the dot is not refreshed after initial load — if Ollama goes down mid-session the dot remains green until page reload. This is acceptable for a local tool.

**Acceptance**: `npm run dev` starts on port 5173; navigating to `/` renders navbar with health dot; no console errors.

**Commands**:
```bash
# Scaffold the project (run once from the repo root — creates frontend/)
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install react-router-dom@^6.26.0
npm install -D tailwindcss@^3.4.0 postcss@^8 autoprefixer
npx tailwindcss init -p
npm run dev
```

**`tailwind.config.js` content array (required)**: `npx tailwindcss init -p` generates an empty `content: []`. Without filling it, Tailwind v3 purges all utility classes and the UI is completely unstyled (no error shown). Update the generated file immediately after init:
```js
// tailwind.config.js
module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: { extend: {} },
  plugins: [],
};
```

**`tsconfig.json` lib requirement**: The default Vite template ships `"lib": ["ES2020", "DOM", "DOM.Iterable"]`. Add `"DOM.AsyncIterable"` to this array — without it TypeScript 5.x will reject `for await` on `ReadableStream` (the SSE body iteration in `sse.ts`):
```json
"lib": ["ES2020", "DOM", "DOM.Iterable", "DOM.AsyncIterable"]
```

---

## FE-02 — Home Page

**Goal**: Grid of CKB cards, create-CKB modal with slug preview, delete confirmation.

**Files / modules**:
- `frontend/src/pages/Home.tsx` — fetches `GET /api/ckbs` on mount; renders `<CKBCard>` grid; floating "New Knowledge Base" button
- `frontend/src/components/CKBCard.tsx` — displays `name`, `source_count`, `chunk_count`, `build_status` badge; "Open" link to `/ckb/:id`; "Delete" button → opens confirmation dialog. Badge mapping (these are the only values the backend emits):
  | `build_status` value | Badge color | When |
  |---|---|---|
  | `"building"` | amber | Newly created CKB (before any ingest) **and** while ingest is running |
  | `"ready"` | green | Ingest completed with ≥1 chunk indexed |
  | `"failed"` | red | Ingest completed with 0 chunks (all sources failed) |
  | `"pending"` | grey | Null-fallback only — API returns this when `build_status` is NULL in DB; should not appear in practice |
  Note: a CKB created via `POST /api/ckbs` has `build_status = "building"` immediately (amber), not grey.
- `frontend/src/components/CreateCKBModal.tsx` — single "Name" field; derives `ckb_id` by lowercasing + replacing spaces/special chars with `-` (regex `[^a-z0-9-]+` → `-`, max 64 chars); shows derived slug as grey subtext; user can edit slug directly; validates pattern `^[a-z0-9_-]{1,64}$` and `ckb_name` ≤200 chars before submit; calls `POST /api/ckbs`; on 201 closes modal and re-fetches grid. **Validation error display**: show a red `<p>` element directly below the offending field (Name or Slug) with the message "Name must not be empty" / "Slug must match pattern ^[a-z0-9_-]{1,64}$"; the submit button is disabled while any validation error is present. Backend 409 (duplicate ckb_id): show a red `<p>` below the slug field: "A knowledge base with this ID already exists."
- `frontend/src/components/ConfirmDialog.tsx` — reusable confirmation dialog with message + confirm/cancel buttons

**API calls**: `GET /api/ckbs`, `POST /api/ckbs`, `DELETE /api/ckbs/:id`

**Acceptance**: home renders cards; create modal derives slug in real-time; delete confirmation fires `DELETE`; grid refreshes after both actions.

---

## FE-03 — CKB Detail — Sources Tab

**Goal**: Source list table, URL ingest field, drag-and-drop file upload, active job progress banner.

**Files / modules**:
- `frontend/src/pages/CKBDetail.tsx` — fetches `GET /api/ckbs/:id` on mount; if the CKB does not exist (404), redirect to `/`; tab state defaults to `"sources"` (sources is the active tab on initial render); passes job-running state down to sub-components.

  **Header**: renders a page header showing `summary.name` as the page title and a `build_status` badge (same color mapping as `CKBCard`). Reserve a right-side slot in the header for the "Open Chat" button — render nothing there in FE-03; the button is added in FE-04.

  **Stale summary handling**: `CKBDetail` exposes a `refetchSummary` callback (re-calls `GET /api/ckbs/:id` and updates its `summary` state). This callback is passed to `SourcesTab`, which passes it to `JobBanner`. `JobBanner` calls `refetchSummary()` alongside `refetchSources()` when a job transitions to `"done"` or `"failed"`. This ensures the header `build_status` badge and `chunk_count` reflect the post-ingest state without requiring a page reload.
- `frontend/src/components/SourcesTab.tsx` — composes all sources-tab sub-components; owns `activeJob: { jobId, ckbId } | null` state; passes `activeJob` and `setActiveJob` as props to `URLIngestField`, `FileUploadZone`, and `JobBanner`; also fetches and owns `sources` list state, passing a `refetchSources` callback to `JobBanner` and `SourceList`; receives a `refetchSummary` callback prop from `CKBDetail` and forwards it to `JobBanner`
- `frontend/src/components/SourceList.tsx` — table rows: `url_original`, status badge, `chunk_count`, `quality_tier` (or `—`), delete button; delete button disabled when `activeJob !== null`; delete calls `DELETE /api/ckbs/:id/sources/:source_id` **with no confirmation dialog** (the delete is low-stakes — the source can be re-ingested); on success calls `refetchSources()`. **Source status badge color mapping**:
  | `status` value | Badge color |
  |---|---|
  | `"done"` | green |
  | `"degraded"` | amber |
  | `"failed"` | red |
  | `"fetching"` | blue |
  | `"pending"` / any other | grey |
- `frontend/src/components/URLIngestField.tsx` — textarea for one or multiple URLs (newline-separated); "Add" button trims lines, filters empty, caps at 50; calls `POST /api/ckbs/:id/sources` with `{ urls }`; on 202 calls `setActiveJob({ jobId, ckbId })`; on 409 shows inline error "Ingest already running — wait for it to finish."
- `frontend/src/components/FileUploadZone.tsx` — drag-and-drop zone accepting `.pdf .docx .txt .html .md`; collects dropped files into a local `queue` state (array); also holds `uploadError: string | null` state for inline error display. Serialization mechanism: a `useEffect` watching `[activeJob, queue, setActiveJob]` fires when `activeJob === null && queue.length > 0`; it dequeues the first file and submits it via `postFormData` to `POST /api/ckbs/:id/sources/upload` (multipart, field name `file`). On 202: clear any prior error, call `setActiveJob({ jobId, ckbId })`. On failure (thrown error or non-202): set `uploadError` to the error message and do NOT call `setActiveJob` — the file is dropped from the queue and the next file (if any) will be tried on the next render. This design means JobBanner clearing `activeJob` automatically triggers the next file's submission; shows queued count badge if `queue.length > 1`. Render `uploadError` as a red `<p>` below the zone; clear it when a new file is dropped. Include `setActiveJob` in the dependency array — it is a stable setter ref from `useState` but must be declared to satisfy the `react-hooks/exhaustive-deps` lint rule.
- `frontend/src/components/JobBanner.tsx` — shown when `activeJob !== null`; uses a `useEffect` to set up a `setInterval` polling `GET /api/ckbs/:id/jobs/:job_id` every 1 s; the `useEffect` **must return a cleanup function that calls `clearInterval`** so the interval is cancelled when the component unmounts (e.g. user navigates away mid-ingest). Rendering by status:
  - `"queued"`: show spinner + label "Preparing ingest…"; no progress bar (sources_total may be 0 at this point)
  - `"running"`: show progress bar only when `sources_total > 0` (guard against 0/0); label "Ingesting {sources_done} of {sources_total}…"; if `sources_total === 0`, show spinner + label "Ingesting…" instead
  - `"done"`: calls `setActiveJob(null)`, `refetchSources()`, `refetchSummary()` (banner disappears immediately)
  - `"failed"`: if `job.error` is non-null, replace the banner content with a red inline error message showing `job.error` for 3 seconds (using `setTimeout`), then call `setActiveJob(null)`, `refetchSources()`, `refetchSummary()` to dismiss. If `job.error` is null, dismiss immediately without a delay.

**API calls**: `GET /api/ckbs/:id/sources`, `POST /api/ckbs/:id/sources`, `POST /api/ckbs/:id/sources/upload`, `GET /api/ckbs/:id/jobs/:job_id`, `DELETE /api/ckbs/:id/sources/:source_id`

**Acceptance**: URL ingest submits job and banner appears + polls; banner disappears on done; delete is disabled during job; file drop queues and serializes uploads.

---

## FE-04 — CKB Detail — Settings Tab + Open Chat Button

**Goal**: Settings tab displaying CKB name (read-only); "Open Chat" navigation button.

**Files / modules**:
- `frontend/src/components/SettingsTab.tsx` — displays `name` and `ckb_id` from the CKBSummary loaded in `CKBDetail`; read-only for now
- `CKBDetail.tsx` update — add "Open Chat" button that navigates to `/ckb/:id/chat`; positioned in tab header area

**Acceptance**: switching to Settings tab renders name; "Open Chat" navigates correctly.

---

## FE-05 — Chat Page

**Goal**: Full-height chat interface with SSE streaming, citation panels, not-found styling, turn history.

**Files / modules**:
- `frontend/src/pages/Chat.tsx` — on mount: calls `POST /api/sessions` with `{ ckb_ids: [id], answer_mode: "short" }` wrapped in a `try/catch`. The `try/catch` must cover **both** HTTP errors (client.ts throws `Error` on `!res.ok`) and network failures (`fetch` throws `TypeError` before any response). In either case, render a centered error message "RAG services unavailable. Is Ollama running?" instead of the chat UI. On success: stores `session_id` in component state and fetches `GET /api/sessions/:id/turns` to populate history (see turn history mapping below). On unmount: call `fetch(\`\${API_BASE}/api/sessions/\${sessionId}\`, { method: "DELETE" })` directly — **do not use `del()` from client.ts** because `useEffect` cleanup functions are synchronous and cannot `await` a Promise; call `fetch(...)` without `await` to fire-and-forget. `API_BASE` is imported from `../api/client` (`import { API_BASE } from "../api/client"`). No error handling needed on this call. "Back to sources" link → `/ckb/:id`.

  **Streaming state model**: `Chat.tsx` maintains the following state:
  - `messages: Array<{role: "user"|"assistant", text: string, citations: CitationEntry[], not_found: boolean, isStreaming: boolean}>` — the full conversation history
  - `isStreaming: boolean` — true while a query is in flight; disables `ChatInput`

  `sendMessage(text)` flow:
  1. Appends a user message to `messages`
  2. Appends a placeholder assistant message `{role: "assistant", text: "", citations: [], not_found: false, isStreaming: true, isError: false}`
  3. Sets `isStreaming = true`
  4. Calls `streamQuery(sessionId, text, onToken, onDone, onError)` where:
     - `onToken(t)`: updates the last message's `text` by appending `t` (via functional state updater — replace last element with `{...last, text: last.text + t}`)
     - `onDone(payload)`: replaces the last message with `{role: "assistant", text: payload.answer, citations: payload.citations, not_found: payload.not_found, isStreaming: false}`; sets `isStreaming = false`
     - `onError(detail)`: replaces the last message with `{...last, text: detail, isStreaming: false, isError: true}`; sets `isStreaming = false`

  Add `isError: boolean` to the message shape (default `false`) so `AssistantBubble` can render the error state.

- `frontend/src/components/MessageList.tsx` — renders `UserBubble` and `AssistantBubble` pairs; auto-scrolls to bottom on new message using a `ref` on the bottom sentinel div (`useEffect` on `messages` → `ref.current?.scrollIntoView({ behavior: "smooth" })`)
- `frontend/src/components/UserBubble.tsx` — right-aligned bubble; props: `{text: string}`
- `frontend/src/components/AssistantBubble.tsx` — left-aligned bubble; props: `{text: string, citations: CitationEntry[], not_found: boolean, isStreaming: boolean, isError?: boolean}`.
  - `isStreaming && !isError`: render `text` as-is (partial) with a blinking cursor (`animate-pulse` span) appended; no citation panel
  - `isError`: render bubble with red border and `text` as the error message; no citation panel
  - `not_found && !isStreaming`: grey background + info icon; render text normally; no citation panel
  - otherwise: white/light background; replace `[D#.C#]` markers with superscript links; collapsible `<CitationPanel>` below if `citations.length > 0`
- `frontend/src/components/CitationPanel.tsx` — collapsible list of citation entries from the `citations` array. Each entry has exactly three fields (from the backend `CitationEntry` dataclass — no others): `citation_id` (e.g. `"D1.C1"`, used as the row label), `doc_id`, `chunk_id`. Render each row as: `[citation_id] — doc: {doc_id} — chunk: {chunk_id}`.
- `frontend/src/components/ChatInput.tsx` — textarea + send button; disabled while streaming; on submit calls `sendMessage()` in parent
- `frontend/src/api/sse.ts` — `streamQuery(sessionId, text, onToken, onDone, onError)`: uses `fetch` + `ReadableStream` (NOT `EventSource`); constructs the URL using `API_BASE` imported from `./client` (`import { API_BASE } from "./client"`); sends `POST /api/sessions/{sessionId}/query` with body `{text, stream: true}` (`stream: true` hardcoded — this function always streams); parses SSE with a string buffer — **accumulate decoded text into a buffer on every chunk, split on `\n\n` only after appending, never parse a partial event block** (a single fetch chunk may contain part of an event or multiple events; splitting before buffering causes silent token corruption). Wrap the entire function body in `try/catch` and call `onError` in the catch block — this covers the case where `fetch()` itself throws (e.g. Ollama process killed, OS-level connection refused) before a response body is received, which would otherwise leave the streaming bubble stuck in `isStreaming: true` forever:
  ```typescript
  export async function streamQuery(...): Promise<void> {
    let settled = false;
    try {
      const res = await fetch(...);
      if (!res.ok || !res.body) {
        onError(`HTTP ${res.status}`);
        return;
      }
      const decoder = new TextDecoder();
      let buffer = "";
      for await (const raw of res.body) {   // iterate res.body directly — NOT res.body.getReader()
        buffer += decoder.decode(raw, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop()!;              // last part may be incomplete — hold for next chunk
        for (const part of parts) { /* parse event: / data: lines */ }
      }
      if (!settled) onError("Stream ended unexpectedly");
    } catch (err) {
      if (!settled) onError(err instanceof Error ? err.message : String(err));
    }
  }
  ```
  **Important**: iterate `res.body` (a `ReadableStream`) directly with `for await` — do **not** call `res.body.getReader()` and iterate the reader. `ReadableStreamDefaultReader` has no `Symbol.asyncIterator`; iterating it fails at runtime. `ReadableStream` itself supports async iteration in all modern browsers and requires `"DOM.AsyncIterable"` in `tsconfig.json` (see FE-01 scaffold note). Calls `onToken(text)` per `token` event; calls `onDone(payload)` on `done` event; calls `onError(detail)` on `error` event. Set `settled = true` inside each of `onDone` and `onError` so the post-loop and catch-block guards can detect whether a terminal event was already delivered.

**SSE event contract** (from backend `sessions.py`):
- `event: token` → `data: {"text": "<token>"}` — append to current bubble
- `event: done` → `data: {"answer", "citations", "not_found", "turn_number", "timings_ms"}` — finalize bubble, attach citations
- `event: error` → `data: {"detail": "..."}` — show error state on bubble

**Citation rendering**: regex `\[D(\d+)\.C(\d+)\]` on final answer text; replace each match with a `<sup>` element containing the marker text (e.g. `D1.C1`) as a clickable link. On click: if the citation panel is collapsed, expand it first, then call `document.getElementById(citation_id)?.scrollIntoView({ behavior: "smooth", block: "nearest" })`. Each citation row in `<CitationPanel>` has `id={entry.citation_id}` set so the scroll target resolves correctly. Citation panel only rendered if `citations.length > 0`.

**Turn history**: `GET /api/sessions/:id/turns` returns `[{turn_number, query, answer, created_at}]`. Map each `TurnRecord` to two entries in `messages` in order:
```typescript
{ role: "user",      text: turn.query,  citations: [], not_found: false, isStreaming: false, isError: false }
{ role: "assistant", text: turn.answer, citations: [], not_found: false, isStreaming: false, isError: false }
```
`citations` is always empty for history entries — citation data is not stored in `turn_trace`. `not_found` defaults to `false` — this flag is not stored in `turn_trace` either. These are rendered as plain user + assistant bubble pairs with no citation panels.

**API calls**: `POST /api/sessions`, `GET /api/sessions/:id/turns`, `POST /api/sessions/:id/query` (SSE), `DELETE /api/sessions/:id`

**Acceptance**: message sent streams tokens into bubble; citation panel expands/collapses; `not_found` bubbles render differently; history loads on mount; session deleted on unmount.

---

## Error Handling

Minimal handling appropriate for a local single-user tool. All errors surface as inline text or redirects — no toast library required.

| Situation | Where | Behavior |
|---|---|---|
| `404` on `GET /api/ckbs/:id` (CKBDetail mount) | `CKBDetail.tsx` | Redirect to `/` |
| `409` on `POST /api/ckbs/:id/sources` (ingest conflict) | `URLIngestField.tsx` | Inline error below field: "Ingest already running — wait for it to finish." |
| `503` or any non-2xx (including network failure) on `POST /api/sessions` | `Chat.tsx` | Replace chat UI with centered message: "RAG services unavailable. Is Ollama running?" |
| `error` SSE event during query | `AssistantBubble` | Render bubble with red border and error text from `detail` field |
| Any unhandled `!res.ok` in `client.ts` | `client.ts` | `throw new Error(await res.text())` — let the calling component decide how to surface it |

Note: `409` on delete-source while ingest is running is unreachable from the UI (delete button is disabled when `activeJob !== null`), so no handling is needed for that case.

---

## API Reference (full table)

| Action | Method | Endpoint |
|---|---|---|
| Load home | GET | `/api/ckbs` |
| Create CKB | POST | `/api/ckbs` |
| Load CKB detail | GET | `/api/ckbs/:id` |
| Delete CKB | DELETE | `/api/ckbs/:id` |
| Load sources | GET | `/api/ckbs/:id/sources` |
| Upload file | POST | `/api/ckbs/:id/sources/upload` (multipart `file`) |
| Ingest URLs | POST | `/api/ckbs/:id/sources` (`{ urls: string[] }`) |
| Poll job | GET | `/api/ckbs/:id/jobs/:job_id` |
| Delete source | DELETE | `/api/ckbs/:id/sources/:source_id` |
| Start session | POST | `/api/sessions` (`{ ckb_ids, answer_mode }`) |
| Send message | POST | `/api/sessions/:id/query` (SSE, `{ text, stream: true }`) |
| Load history | GET | `/api/sessions/:id/turns` |
| Delete session | DELETE | `/api/sessions/:id` |
| Health | GET | `/api/health` |

---

## Key Constraints

- `ckb_id` pattern: `^[a-z0-9_-]{1,64}$` — validated client-side in create modal
- Slug auto-derivation uses `[^a-z0-9-]+` → `-`; note underscore is valid in the backend pattern but the derivation produces hyphens — user can edit the slug directly to use underscores
- `urls` max 50 per ingest request (backend hard limit)
- File types accepted: `.pdf .docx .txt .html .md`
- Backend rejects concurrent ingest jobs with 409 — file upload serializes automatically via the `activeJob` / `useEffect` mechanism in `FileUploadZone`
- Delete source returns 200 + JSON (not 204) — frontend must not treat as error
- SSE requires `fetch` + `ReadableStream`, not `EventSource` (POST request)
- `session_id` lives in React component state only — not persisted to localStorage (intentional for a local tool; hard refresh loses session, which is acceptable)
- Use Tailwind CSS v3 (`^3.4.0`) — v4 has an incompatible CSS-first config format; `tailwind.config.js` is v3 syntax
- Pin React `^18.3.0` — React 19 + React Router 6 has known compatibility issues
- `CitationEntry` has exactly three fields: `citation_id`, `doc_id`, `chunk_id` — do not expect `score` or `text_preview`
