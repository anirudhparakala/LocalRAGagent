export interface CKBSummary {
  ckb_id: string;
  name: string;
  created_at: string;
  build_status: "building" | "ready" | "failed" | "pending";
  source_count: number;
  chunk_count: number;
}

export interface Message {
  role: "user" | "assistant";
  text: string;
  citations: CitationEntry[];
  not_found: boolean;
  isStreaming: boolean;
  isError: boolean;
}

export interface SourceRecord {
  source_id: string;
  url_original: string;
  url_final: string | null;
  status: string;
  chunk_count: number;
  quality_tier: string | null;
  fetched_at: string | null;
  error_reason: string | null;
}

export interface JobStatus {
  job_id: string;
  ckb_id: string;
  status: "queued" | "running" | "done" | "failed";
  created_at: string;
  completed_at: string | null;
  sources_total: number;
  sources_done: number;
  sources_failed: number;
  error: string | null;
  result: Record<string, unknown> | null;
}

export interface SessionInfo {
  session_id: string;
  ckb_ids: string[];
  answer_mode: string;
  turn_count: number;
  created_at: string;
  last_updated_at: string;
}

export interface TurnRecord {
  turn_number: number;
  query: string;
  answer: string;
  created_at: string;
}

export interface CitationEntry {
  citation_id: string;
  chunk_id: string;
  doc_id: string;
  doc_title: string | null;
  doc_url: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  qdrant: boolean;
  ollama_embed: boolean;
  ollama_generate: boolean;
  checks: Record<string, unknown>;
}

export interface JobAccepted {
  job_id: string;
}
