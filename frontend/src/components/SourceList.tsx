import { del } from "../api/client";
import type { SourceRecord } from "../api/types";

interface Props {
  ckbId: string;
  sources: SourceRecord[];
  activeJob: { jobId: string; ckbId: string } | null;
  refetchSources: () => void;
}

const SOURCE_STATUS_BADGE: Record<string, string> = {
  done: "text-emerald-400 bg-emerald-400/10",
  degraded: "text-amber-400 bg-amber-400/10",
  failed: "text-red-400 bg-red-400/10",
  fetching: "text-blue-400 bg-blue-400/10",
};

function SourceStatusBadge({ status }: { status: string }) {
  const cls = SOURCE_STATUS_BADGE[status] ?? "text-zinc-400 bg-zinc-400/10";
  return (
    <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${cls}`}>
      {status}
    </span>
  );
}

export default function SourceList({
  ckbId,
  sources,
  activeJob,
  refetchSources,
}: Props) {
  async function handleDelete(sourceId: string) {
    await del(`/api/ckbs/${ckbId}/sources/${sourceId}`);
    refetchSources();
  }

  if (sources.length === 0) {
    return (
      <p className="text-zinc-500 text-sm py-4">
        No sources yet. Add URLs or upload files above.
      </p>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-zinc-500 text-xs uppercase tracking-widest border-b border-zinc-800">
            <th className="text-left py-2 pr-4">URL</th>
            <th className="text-left py-2 pr-4">Status</th>
            <th className="text-left py-2 pr-4">Chunks</th>
            <th className="text-left py-2 pr-4">Quality</th>
            <th className="py-2" />
          </tr>
        </thead>
        <tbody>
          {sources.map((s) => (
            <tr
              key={s.source_id}
              className="border-b border-zinc-800/50 hover:bg-zinc-900/50"
            >
              <td className="py-2 pr-4 text-zinc-300 max-w-xs truncate">
                <span title={s.url_original}>{s.url_original}</span>
              </td>
              <td className="py-2 pr-4">
                <SourceStatusBadge status={s.status} />
              </td>
              <td className="py-2 pr-4 text-zinc-400">{s.chunk_count}</td>
              <td className="py-2 pr-4 text-zinc-400">
                {s.quality_tier ?? "—"}
              </td>
              <td className="py-2 text-right">
                <button
                  onClick={() => handleDelete(s.source_id)}
                  disabled={activeJob !== null}
                  className="text-red-400 border border-red-400/20 hover:bg-red-400/10 px-2 py-1 rounded-md transition-colors text-xs disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none"
                >
                  Delete
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
