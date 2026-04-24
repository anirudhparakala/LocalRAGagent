import type { CKBSummary } from "../api/types";

interface Props {
  summary: CKBSummary;
}

export default function SettingsTab({ summary }: Props) {
  return (
    <div className="flex flex-col gap-6 max-w-lg">
      <div>
        <label className="text-zinc-500 text-xs uppercase tracking-widest block mb-1">
          Name
        </label>
        <p className="text-white">{summary.name}</p>
      </div>
      <div>
        <label className="text-zinc-500 text-xs uppercase tracking-widest block mb-1">
          ID
        </label>
        <p className="text-zinc-400 font-mono text-sm">{summary.ckb_id}</p>
      </div>
      <div>
        <label className="text-zinc-500 text-xs uppercase tracking-widest block mb-1">
          Created
        </label>
        <p className="text-zinc-400 text-sm">
          {summary.created_at
            ? new Date(summary.created_at).toLocaleString()
            : "—"}
        </p>
      </div>
    </div>
  );
}
