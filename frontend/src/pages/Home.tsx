import { useEffect, useState } from "react";
import { get } from "../api/client";
import type { CKBSummary } from "../api/types";
import CKBCard from "../components/CKBCard";
import CreateCKBModal from "../components/CreateCKBModal";

export default function Home() {
  const [ckbs, setCkbs] = useState<CKBSummary[]>([]);
  const [showCreate, setShowCreate] = useState(false);
  const [loading, setLoading] = useState(true);

  async function fetchCkbs() {
    try {
      const data = await get<CKBSummary[]>("/api/ckbs");
      setCkbs(data);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchCkbs();
  }, []);

  return (
    <div className="max-w-5xl mx-auto px-6 py-10">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-white text-2xl font-semibold">Knowledge Bases</h1>
        <button
          onClick={() => setShowCreate(true)}
          className="bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors"
        >
          New Knowledge Base
        </button>
      </div>

      {loading ? (
        <div className="flex justify-center py-20">
          <span className="w-6 h-6 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin" />
        </div>
      ) : ckbs.length === 0 ? (
        <div className="text-center py-20 text-zinc-500">
          No knowledge bases yet. Create one to get started.
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {ckbs.map((ckb) => (
            <CKBCard
              key={ckb.ckb_id}
              ckb={ckb}
              onDeleted={fetchCkbs}
            />
          ))}
        </div>
      )}

      {showCreate && (
        <CreateCKBModal
          onCreated={() => {
            setShowCreate(false);
            fetchCkbs();
          }}
          onCancel={() => setShowCreate(false)}
        />
      )}
    </div>
  );
}
