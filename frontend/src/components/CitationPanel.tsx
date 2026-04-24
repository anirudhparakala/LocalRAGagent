import { useState } from "react";
import type { CitationEntry } from "../api/types";

interface Props {
  citations: CitationEntry[];
}

export default function CitationPanel({ citations }: Props) {
  const [open, setOpen] = useState(false);

  if (citations.length === 0) return null;

  return (
    <div className="mt-3 border-t border-zinc-800 pt-3">
      <button
        onClick={() => setOpen((v) => !v)}
        className="text-zinc-500 text-xs uppercase tracking-widest hover:text-zinc-400 transition-colors"
      >
        {open ? "▲" : "▼"} {citations.length} citation{citations.length !== 1 ? "s" : ""}
      </button>
      {open && (
        <ul className="mt-2 flex flex-col gap-1">
          {citations.map((c) => (
            <li
              key={c.citation_id}
              id={c.citation_id}
              className="text-xs text-zinc-400 font-mono"
            >
              [{c.citation_id}] — doc: {c.doc_id} — chunk: {c.chunk_id}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
