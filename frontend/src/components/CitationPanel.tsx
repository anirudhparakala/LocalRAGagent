import { useState } from "react";
import type { CitationEntry } from "../api/types";

interface Props {
  citations: CitationEntry[];
}

function isExternalUrl(url: string | null): boolean {
  if (!url) return false;
  return url.startsWith("http://") || url.startsWith("https://");
}

function displayTitle(c: CitationEntry): string {
  const t = c.doc_title;
  if (t && t !== "Untitled" && t !== "scientific") return t;
  // Fall back to the citation label — better than a hash
  return `Source ${c.citation_id.split(".")[0]}`;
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
          {citations.map((c) => {
            const title = displayTitle(c);
            const url = isExternalUrl(c.doc_url) ? c.doc_url! : null;
            return (
              <li
                key={c.citation_id}
                id={c.citation_id}
                className="text-xs text-zinc-400 flex gap-2 items-baseline"
              >
                <span className="text-zinc-500 font-mono shrink-0">[{c.citation_id}]</span>
                <span className="min-w-0">
                  {url ? (
                    <a
                      href={url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-blue-400 hover:text-blue-300 hover:underline break-all"
                    >
                      {title}
                    </a>
                  ) : (
                    <span className="break-all">{title}</span>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
