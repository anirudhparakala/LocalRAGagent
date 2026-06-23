import { useEffect, useRef, useState } from "react";
import { postFormData } from "../api/client";
import type { JobAccepted } from "../api/types";

interface Props {
  ckbId: string;
  activeJob: { jobId: string; ckbId: string } | null;
  setActiveJob: (job: { jobId: string; ckbId: string } | null) => void;
}

const ACCEPTED = new Set([".pdf", ".docx", ".txt", ".html", ".md"]);

function ext(name: string): string {
  const i = name.lastIndexOf(".");
  return i >= 0 ? name.slice(i).toLowerCase() : "";
}

export default function FileUploadZone({ ckbId, activeJob, setActiveJob }: Props) {
  const [queue, setQueue] = useState<File[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function addFiles(files: FileList | null) {
    if (!files) return;
    const valid = Array.from(files).filter((f) => ACCEPTED.has(ext(f.name)));
    if (valid.length === 0) return;
    setUploadError(null);
    setQueue((q) => [...q, ...valid]);
  }

  // Serialised upload: fire when no job is running and queue has items
  useEffect(() => {
    if (activeJob !== null || queue.length === 0) return;

    const [next, ...rest] = queue;
    setQueue(rest);

    const fd = new FormData();
    fd.append("file", next);

    postFormData<JobAccepted>(`/api/ckbs/${ckbId}/sources/upload`, fd)
      .then((res) => {
        setUploadError(null);
        setActiveJob({ jobId: res.job_id, ckbId });
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        setUploadError(msg);
        // file is dropped; next file will be tried on next render
      });
  }, [activeJob, queue, setActiveJob, ckbId]);

  return (
    <div className="flex flex-col gap-2">
      <label className="text-zinc-500 text-xs uppercase tracking-widest">
        Upload files (.pdf .docx .txt .html .md)
      </label>
      <div
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
          dragging
            ? "border-zinc-500 bg-zinc-800/50"
            : "border-zinc-800 hover:border-zinc-700"
        }`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          setUploadError(null);
          addFiles(e.dataTransfer.files);
        }}
      >
        <p className="text-zinc-400 text-sm">
          Drag &amp; drop files here, or click to browse
        </p>
        {queue.length > 1 && (
          <p className="text-zinc-500 text-xs mt-1">
            {queue.length} file{queue.length !== 1 ? "s" : ""} queued
          </p>
        )}
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.html,.md"
          className="hidden"
          onChange={(e) => {
            addFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>
      {uploadError && (
        <p className="text-red-400 text-xs">{uploadError}</p>
      )}
    </div>
  );
}
