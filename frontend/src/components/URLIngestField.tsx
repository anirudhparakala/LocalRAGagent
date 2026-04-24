import { useState } from "react";
import { post } from "../api/client";
import type { JobAccepted } from "../api/types";

interface Props {
  ckbId: string;
  activeJob: { jobId: string; ckbId: string } | null;
  setActiveJob: (job: { jobId: string; ckbId: string } | null) => void;
}

export default function URLIngestField({ ckbId, activeJob, setActiveJob }: Props) {
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function handleAdd() {
    const urls = text
      .split("\n")
      .map((u) => u.trim())
      .filter(Boolean)
      .slice(0, 50);

    if (urls.length === 0) return;
    setSubmitting(true);
    setError("");
    try {
      const res = await post<JobAccepted>(`/api/ckbs/${ckbId}/sources`, {
        urls,
      });
      setText("");
      setActiveJob({ jobId: res.job_id, ckbId });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("409")) {
        setError("Ingest already running — wait for it to finish.");
      } else {
        setError(msg);
      }
    } finally {
      setSubmitting(false);
    }
  }

  const disabled = !!activeJob || submitting;

  return (
    <div className="flex flex-col gap-2">
      <label className="text-zinc-500 text-xs uppercase tracking-widest">
        Add URLs (one per line, max 50)
      </label>
      <textarea
        className="w-full bg-zinc-900 border border-zinc-800 text-white placeholder-zinc-600 rounded-md px-3 py-2 focus:outline-none focus:ring-1 focus:ring-white/30 focus:border-zinc-600 transition-colors resize-none text-sm"
        rows={3}
        placeholder={"https://example.com/page\nhttps://en.wikipedia.org/wiki/..."}
        value={text}
        onChange={(e) => setText(e.target.value)}
        disabled={disabled}
      />
      {error && <p className="text-red-400 text-xs">{error}</p>}
      <div className="flex justify-end">
        <button
          onClick={handleAdd}
          disabled={disabled || !text.trim()}
          className="bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors text-sm disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none"
        >
          Add
        </button>
      </div>
    </div>
  );
}
