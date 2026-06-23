import { API_BASE } from "./client";
import type { CitationEntry } from "./types";

export interface DonePayload {
  answer: string;
  citations: CitationEntry[];
  not_found: boolean;
  turn_number: number;
  timings_ms: Record<string, number>;
  retry?: boolean;
}

function parseBlock(block: string, onToken: (t: string) => void, onDone: (p: DonePayload) => void, onError: (d: string) => void): boolean {
  const lines = block.split("\n");
  let eventType = "";
  let dataLine = "";
  for (const line of lines) {
    if (line.startsWith("event: ")) eventType = line.slice(7).trim();
    else if (line.startsWith("data: ")) dataLine = line.slice(6).trim();
  }
  if (!dataLine) return false;

  try {
    const parsed = JSON.parse(dataLine);
    if (eventType === "token") {
      onToken(parsed.text as string);
    } else if (eventType === "done") {
      onDone(parsed as DonePayload);
      return true;
    } else if (eventType === "error") {
      onError(parsed.detail as string);
      return true;
    }
  } catch {
    // malformed JSON — skip
  }
  return false;
}

export async function streamQuery(
  sessionId: string,
  text: string,
  onToken: (t: string) => void,
  onDone: (payload: DonePayload) => void,
  onError: (detail: string) => void
): Promise<void> {
  let settled = false;

  try {
    const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, stream: true }),
    });

    if (!res.ok || !res.body) {
      onError(`HTTP ${res.status}`);
      return;
    }

    const decoder = new TextDecoder();
    let buffer = "";

    for await (const raw of res.body) {
      buffer += decoder.decode(raw, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      const parts = buffer.split("\n\n");
      buffer = parts.pop()!;

      for (const part of parts) {
        if (parseBlock(part, onToken, (p) => { settled = true; onDone(p); }, (d) => { settled = true; onError(d); })) {
          break;
        }
      }
    }

    // Flush remaining buffer — stream may close without a trailing \n\n
    if (!settled && buffer.trim()) {
      buffer = buffer.replace(/\r\n/g, "\n");
      parseBlock(buffer, onToken, (p) => { settled = true; onDone(p); }, (d) => { settled = true; onError(d); });
    }

    if (!settled) onError("Stream ended unexpectedly");
  } catch (err) {
    if (!settled)
      onError(err instanceof Error ? err.message : String(err));
  }
}
