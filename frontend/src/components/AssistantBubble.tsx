import CitationPanel from "./CitationPanel";
import type { CitationEntry } from "../api/types";

interface Props {
  text: string;
  citations: CitationEntry[];
  not_found: boolean;
  isStreaming: boolean;
  isError?: boolean;
}

const CITATION_RE = /\[D(\d+)\.C(\d+)\]/g;

function renderWithCitations(
  text: string,
  citations: CitationEntry[],
  onCitationClick: (id: string) => void
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let last = 0;
  let match: RegExpExecArray | null;

  CITATION_RE.lastIndex = 0;
  while ((match = CITATION_RE.exec(text)) !== null) {
    if (match.index > last) {
      nodes.push(text.slice(last, match.index));
    }
    const label = match[0].slice(1, -1); // "D1.C1"
    const entry = citations.find(c => c.citation_id === label);
    const displayLabel =
      entry?.doc_title && entry.doc_title !== "Untitled" && entry.doc_title !== "scientific"
        ? `[${entry.doc_title}]`
        : `[${label}]`;
    nodes.push(
      <sup key={match.index}>
        <button
          className="text-zinc-400 hover:text-white text-xs transition-colors"
          onClick={() => onCitationClick(label)}
        >
          {displayLabel}
        </button>
      </sup>
    );
    last = match.index + match[0].length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

export default function AssistantBubble({
  text,
  citations,
  not_found,
  isStreaming,
  isError = false,
}: Props) {
  function handleCitationClick(id: string) {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  if (isError) {
    return (
      <div className="flex justify-start">
        <div className="bg-zinc-900 border border-red-400/30 text-red-400 rounded-2xl rounded-tl-sm px-4 py-3 max-w-[75%] text-sm">
          {text}
        </div>
      </div>
    );
  }

  if (isStreaming) {
    return (
      <div className="flex justify-start">
        <div className="bg-zinc-900 border border-zinc-800 text-zinc-100 rounded-2xl rounded-tl-sm px-4 py-3 max-w-[75%] text-sm whitespace-pre-wrap">
          {text}
          <span className="inline-block w-1 h-4 bg-zinc-400 ml-0.5 animate-pulse align-middle" />
        </div>
      </div>
    );
  }

  if (not_found) {
    return (
      <div className="flex justify-start">
        <div className="bg-zinc-900 border border-zinc-800 text-zinc-500 rounded-2xl rounded-tl-sm px-4 py-3 max-w-[75%] text-sm">
          {text || "Not found in selected sources."}
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div className="bg-zinc-900 border border-zinc-800 text-zinc-100 rounded-2xl rounded-tl-sm px-4 py-3 max-w-[75%] text-sm">
        <div className="whitespace-pre-wrap">
          {renderWithCitations(text, citations, handleCitationClick)}
        </div>
        <CitationPanel citations={citations} />
      </div>
    </div>
  );
}
