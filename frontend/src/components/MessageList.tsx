import { useEffect, useRef } from "react";
import type { Message } from "../api/types";
import UserBubble from "./UserBubble";
import AssistantBubble from "./AssistantBubble";

interface Props {
  messages: Message[];
}

export default function MessageList({ messages }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <div className="flex flex-col gap-4 py-4">
      {messages.map((msg, i) =>
        msg.role === "user" ? (
          <UserBubble key={i} text={msg.text} />
        ) : (
          <AssistantBubble
            key={i}
            text={msg.text}
            citations={msg.citations}
            not_found={msg.not_found}
            isStreaming={msg.isStreaming}
            isError={msg.isError}
          />
        )
      )}
      <div ref={bottomRef} />
    </div>
  );
}
