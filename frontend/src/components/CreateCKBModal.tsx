import { useState } from "react";
import { post } from "../api/client";
import type { CKBSummary } from "../api/types";

interface Props {
  onCreated: () => void;
  onCancel: () => void;
}

function deriveSlag(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
}

const SLUG_PATTERN = /^[a-z0-9_-]{1,64}$/;

export default function CreateCKBModal({ onCreated, onCancel }: Props) {
  const [name, setName] = useState("");
  const [slug, setSlug] = useState("");
  const [slugEdited, setSlugEdited] = useState(false);
  const [nameError, setNameError] = useState("");
  const [slugError, setSlugError] = useState("");
  const [apiError, setApiError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  function handleNameChange(v: string) {
    setName(v);
    setNameError(v.trim() ? "" : "Name must not be empty");
    if (!slugEdited) setSlug(deriveSlag(v));
  }

  function handleSlugChange(v: string) {
    setSlugEdited(true);
    setSlug(v);
    setSlugError(
      SLUG_PATTERN.test(v) ? "" : "Slug must match pattern ^[a-z0-9_-]{1,64}$"
    );
  }

  const canSubmit =
    !nameError &&
    !slugError &&
    !slugError &&
    name.trim() &&
    slug &&
    !submitting;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) {
      setNameError("Name must not be empty");
      return;
    }
    if (!SLUG_PATTERN.test(slug)) {
      setSlugError("Slug must match pattern ^[a-z0-9_-]{1,64}$");
      return;
    }
    setSubmitting(true);
    setApiError("");
    try {
      await post<CKBSummary>("/api/ckbs", {
        ckb_id: slug,
        ckb_name: name.trim(),
      });
      onCreated();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("409") || msg.toLowerCase().includes("already exists")) {
        setSlugError("A knowledge base with this ID already exists.");
      } else {
        setApiError(msg);
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="bg-zinc-900 border border-zinc-800 rounded-lg p-6 w-full max-w-md">
        <h2 className="text-white font-semibold text-lg mb-5">
          New Knowledge Base
        </h2>
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div>
            <label className="text-zinc-500 text-xs uppercase tracking-widest block mb-1">
              Name
            </label>
            <input
              className="w-full bg-zinc-900 border border-zinc-800 text-white placeholder-zinc-600 rounded-md px-3 py-2 focus:outline-none focus:ring-1 focus:ring-white/30 focus:border-zinc-600 transition-colors"
              placeholder="My Research Base"
              value={name}
              onChange={(e) => handleNameChange(e.target.value)}
              maxLength={200}
            />
            {nameError && (
              <p className="text-red-400 text-xs mt-1">{nameError}</p>
            )}
          </div>
          <div>
            <label className="text-zinc-500 text-xs uppercase tracking-widest block mb-1">
              ID (slug)
            </label>
            <input
              className="w-full bg-zinc-900 border border-zinc-800 text-white placeholder-zinc-600 rounded-md px-3 py-2 focus:outline-none focus:ring-1 focus:ring-white/30 focus:border-zinc-600 transition-colors"
              placeholder="my-research-base"
              value={slug}
              onChange={(e) => handleSlugChange(e.target.value)}
            />
            {!slugError && slug && (
              <p className="text-zinc-500 text-xs mt-1">ID: {slug}</p>
            )}
            {slugError && (
              <p className="text-red-400 text-xs mt-1">{slugError}</p>
            )}
          </div>
          {apiError && (
            <p className="text-red-400 text-sm">{apiError}</p>
          )}
          <div className="flex gap-3 justify-end mt-2">
            <button
              type="button"
              onClick={onCancel}
              className="border border-zinc-700 text-zinc-300 hover:bg-zinc-800 px-4 py-2 rounded-md transition-colors"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={!canSubmit}
              className="bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none"
            >
              {submitting ? "Creating…" : "Create"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
