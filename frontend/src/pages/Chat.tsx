import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { Link, useParams } from "react-router-dom";
import { API_BASE, post } from "../api/client";
import { streamQuery } from "../api/sse";
import type { Message, SessionInfo, TurnRecord } from "../api/types";
import MessageList from "../components/MessageList";
import ChatInput from "../components/ChatInput";

export default function Chat() {
  const { id: ckbId } = useParams<{ id: string }>();
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);
  const initRan = useRef(false);
  const sessionIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (initRan.current) return;
    initRan.current = true;

    async function init() {
      try {
        const session = await post<SessionInfo>("/api/sessions", {
          ckb_ids: [ckbId],
          answer_mode: "short",
        });

        sessionIdRef.current = session.session_id;
        setSessionId(session.session_id);

        // Load turn history
        const res = await fetch(
          `${API_BASE}/api/sessions/${session.session_id}/turns`
        );
        if (res.ok) {
          const turns: TurnRecord[] = await res.json();
          const history: Message[] = turns.flatMap((t) => [
            {
              role: "user" as const,
              text: t.query,
              citations: [],
              not_found: false,
              isStreaming: false,
              isError: false,
            },
            {
              role: "assistant" as const,
              text: t.answer,
              citations: [],
              not_found: false,
              isStreaming: false,
              isError: false,
            },
          ]);
          setMessages(history);
        }
      } catch {
        setInitError("RAG services unavailable. Is Ollama running?");
      }
    }

    init();

    return () => {
      // Fire-and-forget session delete on unmount
      if (sessionIdRef.current) {
        fetch(`${API_BASE}/api/sessions/${sessionIdRef.current}`, { method: "DELETE" });
      }
    };
  }, [ckbId]);

  async function sendMessage(text: string) {
    if (!sessionId || isStreaming) return;

    const userMsg: Message = {
      role: "user",
      text,
      citations: [],
      not_found: false,
      isStreaming: false,
      isError: false,
    };
    const placeholder: Message = {
      role: "assistant",
      text: "",
      citations: [],
      not_found: false,
      isStreaming: true,
      isError: false,
    };

    setMessages((prev) => [...prev, userMsg, placeholder]);
    setIsStreaming(true);

    const MAX_RETRIES = 2;

    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      // On retry: clear accumulated tokens so the new stream starts fresh
      if (attempt > 0) {
        setMessages((prev) => [
          ...prev.slice(0, -1),
          { role: "assistant", text: "", citations: [], not_found: false, isStreaming: true, isError: false },
        ]);
      }

      let shouldRetry = false;

      await streamQuery(
        sessionId,
        text,
        (token) => {
          flushSync(() => {
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              return [
                ...prev.slice(0, -1),
                { ...last, text: last.text + token },
              ];
            });
          });
        },
        (payload) => {
          if (payload.retry && attempt < MAX_RETRIES) {
            shouldRetry = true;
            return;
          }
          setMessages((prev) => [
            ...prev.slice(0, -1),
            {
              role: "assistant",
              text: payload.answer,
              citations: payload.citations,
              not_found: payload.not_found,
              isStreaming: false,
              isError: false,
            },
          ]);
          setIsStreaming(false);
        },
        (detail) => {
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            return [
              ...prev.slice(0, -1),
              { ...last, text: detail, isStreaming: false, isError: true },
            ];
          });
          setIsStreaming(false);
        }
      );

      if (!shouldRetry) break;
    }
  }

  if (initError) {
    return (
      <div className="flex flex-col items-center justify-center h-[calc(100vh-57px)] gap-4">
        <p className="text-zinc-400 text-center max-w-sm">{initError}</p>
        <Link
          to={`/ckb/${ckbId}`}
          className="text-zinc-500 hover:text-zinc-300 text-sm transition-colors"
        >
          ← Back to sources
        </Link>
      </div>
    );
  }

  if (!sessionId) {
    return (
      <div className="flex justify-center items-center h-[calc(100vh-57px)]">
        <span className="w-6 h-6 rounded-full border-2 border-zinc-700 border-t-zinc-300 animate-spin" />
      </div>
    );
  }

  return (
    <div className="flex flex-col h-[calc(100vh-57px)] max-w-3xl mx-auto px-4">
      {/* Back link */}
      <div className="py-3 border-b border-zinc-800">
        <Link
          to={`/ckb/${ckbId}`}
          className="text-zinc-500 hover:text-zinc-300 text-sm transition-colors"
        >
          ← Back to sources
        </Link>
      </div>

      {/* Message list */}
      <div className="flex-1 overflow-y-auto">
        {messages.length === 0 ? (
          <div className="flex items-center justify-center h-full text-zinc-600 text-sm">
            Ask a question about your knowledge base.
          </div>
        ) : (
          <MessageList messages={messages} />
        )}
      </div>

      {/* Input */}
      <div className="py-4 border-t border-zinc-800">
        <ChatInput onSend={sendMessage} disabled={isStreaming} />
      </div>
    </div>
  );
}
