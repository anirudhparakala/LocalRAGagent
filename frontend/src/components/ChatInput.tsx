import { useState } from "react";

interface Props {
  onSend: (text: string) => void;
  disabled: boolean;
}

export default function ChatInput({ onSend, disabled }: Props) {
  const [text, setText] = useState("");

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setText("");
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e as unknown as React.FormEvent);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="flex gap-2 items-end">
      <textarea
        className="flex-1 bg-zinc-900 border border-zinc-800 text-white placeholder-zinc-600 rounded-md px-3 py-2 focus:outline-none focus:ring-1 focus:ring-white/30 focus:border-zinc-600 transition-colors resize-none text-sm"
        rows={2}
        placeholder="Ask a question… (Enter to send, Shift+Enter for newline)"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={handleKeyDown}
        disabled={disabled}
      />
      <button
        type="submit"
        disabled={disabled || !text.trim()}
        className="bg-white text-zinc-950 hover:bg-zinc-100 font-medium px-4 py-2 rounded-md transition-colors text-sm disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none self-stretch"
      >
        Send
      </button>
    </form>
  );
}
