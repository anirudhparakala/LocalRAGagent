import { useState } from "react";
import { Link } from "react-router-dom";
import type { CKBSummary } from "../api/types";
import { del } from "../api/client";
import ConfirmDialog from "./ConfirmDialog";

interface Props {
  ckb: CKBSummary;
  onDeleted: () => void;
}

const STATUS_BADGE: Record<
  string,
  { label: string; classes: string }
> = {
  ready: {
    label: "ready",
    classes: "text-emerald-400 bg-emerald-400/10",
  },
  failed: {
    label: "failed",
    classes: "text-red-400 bg-red-400/10",
  },
  building: {
    label: "building",
    classes: "text-amber-400 bg-amber-400/10",
  },
  pending: {
    label: "pending",
    classes: "text-zinc-400 bg-zinc-400/10",
  },
};

function StatusBadge({ status }: { status: string }) {
  const cfg = STATUS_BADGE[status] ?? STATUS_BADGE.pending;
  return (
    <span
      className={`text-xs font-medium px-2 py-0.5 rounded-full ${cfg.classes}`}
    >
      {cfg.label}
    </span>
  );
}

export default function CKBCard({ ckb, onDeleted }: Props) {
  const [confirming, setConfirming] = useState(false);

  async function handleDelete() {
    await del(`/api/ckbs/${ckb.ckb_id}`);
    onDeleted();
  }

  return (
    <>
      <div className="bg-zinc-900 border border-zinc-800 rounded-lg p-5 flex flex-col gap-3 hover:border-zinc-700 transition-colors">
        <div className="flex items-start justify-between gap-2">
          <h2 className="text-white font-medium truncate">{ckb.name}</h2>
          <StatusBadge status={ckb.build_status} />
        </div>
        <div className="text-zinc-400 text-sm flex gap-4">
          <span>{ckb.source_count} sources</span>
          <span>{ckb.chunk_count.toLocaleString()} chunks</span>
        </div>
        <div className="flex gap-2 mt-auto">
          <Link
            to={`/ckb/${ckb.ckb_id}`}
            className="flex-1 text-center bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors text-sm"
          >
            Open
          </Link>
          <button
            onClick={() => setConfirming(true)}
            className="text-red-400 border border-red-400/20 hover:bg-red-400/10 px-4 py-2 rounded-md transition-colors text-sm"
          >
            Delete
          </button>
        </div>
      </div>
      {confirming && (
        <ConfirmDialog
          message={`Delete "${ckb.name}"? This cannot be undone.`}
          onConfirm={handleDelete}
          onCancel={() => setConfirming(false)}
        />
      )}
    </>
  );
}
