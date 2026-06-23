import { useEffect, useState } from "react";
import { useNavigate, useParams, Link } from "react-router-dom";
import { get } from "../api/client";
import type { CKBSummary, SourceRecord } from "../api/types";
import SourcesTab from "../components/SourcesTab";
import SettingsTab from "../components/SettingsTab";

type Tab = "sources" | "settings";

const STATUS_BADGE: Record<string, string> = {
  ready: "text-emerald-400 bg-emerald-400/10",
  failed: "text-red-400 bg-red-400/10",
  building: "text-amber-400 bg-amber-400/10",
  pending: "text-zinc-400 bg-zinc-400/10",
};

function StatusBadge({ status }: { status: string }) {
  const cls = STATUS_BADGE[status] ?? STATUS_BADGE.pending;
  return (
    <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${cls}`}>
      {status}
    </span>
  );
}

export default function CKBDetail() {
  const { id: ckbId } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [summary, setSummary] = useState<CKBSummary | null>(null);
  const [sources, setSources] = useState<SourceRecord[]>([]);
  const [tab, setTab] = useState<Tab>("sources");
  const [loading, setLoading] = useState(true);

  async function fetchSummary() {
    try {
      const data = await get<CKBSummary>(`/api/ckbs/${ckbId}`);
      setSummary(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("404")) navigate("/");
    }
  }

  async function fetchSources() {
    try {
      const data = await get<SourceRecord[]>(`/api/ckbs/${ckbId}/sources`);
      setSources(data);
    } catch {
      // non-fatal
    }
  }

  useEffect(() => {
    Promise.all([fetchSummary(), fetchSources()]).finally(() =>
      setLoading(false)
    );
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ckbId]);

  if (loading) {
    return (
      <div className="flex justify-center py-20">
        <span className="w-6 h-6 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin" />
      </div>
    );
  }

  if (!summary) return null;

  return (
    <div className="max-w-5xl mx-auto px-6 py-10">
      {/* Header */}
      <div className="flex items-center justify-between mb-8">
        <div className="flex items-center gap-3">
          <Link to="/" className="text-zinc-500 hover:text-zinc-300 text-sm transition-colors">
            ← All KBs
          </Link>
          <span className="text-zinc-700">/</span>
          <h1 className="text-white text-xl font-semibold">{summary.name}</h1>
          <StatusBadge status={summary.build_status} />
        </div>
        <Link
          to={`/ckb/${ckbId}/chat`}
          className="bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors text-sm"
        >
          Open Chat
        </Link>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 border-b border-zinc-800 mb-6">
        {(["sources", "settings"] as Tab[]).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-2 text-sm font-medium capitalize transition-colors ${
              tab === t
                ? "text-white border-b-2 border-white -mb-px"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            {t}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {tab === "sources" ? (
        <SourcesTab
          ckbId={ckbId!}
          sources={sources}
          refetchSources={fetchSources}
          refetchSummary={fetchSummary}
        />
      ) : (
        <SettingsTab summary={summary} />
      )}
    </div>
  );
}
