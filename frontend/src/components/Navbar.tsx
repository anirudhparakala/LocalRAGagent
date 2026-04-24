import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { get } from "../api/client";
import type { HealthResponse } from "../api/types";

type DotState = "loading" | "ok" | "degraded";

export default function Navbar() {
  const [dot, setDot] = useState<DotState>("loading");

  useEffect(() => {
    get<HealthResponse>("/api/health")
      .then((h) => setDot(h.status === "ok" ? "ok" : "degraded"))
      .catch(() => setDot("degraded"));
  }, []);

  const dotColor =
    dot === "ok"
      ? "bg-emerald-400"
      : dot === "degraded"
      ? "bg-amber-400"
      : "bg-zinc-500";

  return (
    <nav className="border-b border-zinc-800 px-6 py-3 flex items-center justify-between">
      <Link to="/" className="text-white font-semibold tracking-tight">
        RAG
      </Link>
      <div className="flex items-center gap-2">
        <span className="text-zinc-500 text-xs uppercase tracking-widest">
          Services
        </span>
        <span
          className={`w-2 h-2 rounded-full ${dotColor}`}
          title={dot}
        />
      </div>
    </nav>
  );
}
