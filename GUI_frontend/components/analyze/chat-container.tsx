"use client";
import { useRef, useEffect } from "react";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { ChatMessage } from "@/lib/types";
import { UserMessage } from "./user-message";
import { AnalysisMessage } from "./analysis-message";

export function ChatContainer({ messages }: { messages: ChatMessage[] }) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <ScrollArea className="flex-1">
      <div className="mx-auto max-w-3xl space-y-6 px-4 py-6 md:px-12">
        {messages.map((msg) =>
          msg.role === "user" ? (
            <UserMessage key={msg.id} content={msg.content} />
          ) : msg.result ? (
            <AnalysisMessage
              key={msg.id}
              result={msg.result}
              userContent={msg.content}
            />
          ) : (
            <div key={msg.id} className="flex justify-start">
              <div className="rounded-2xl rounded-tl-sm border bg-neutral-50 px-5 py-3 text-sm text-red-500 dark:border-neutral-700 dark:bg-neutral-800/50">
                Analysis failed. Is the backend running?
              </div>
            </div>
          )
        )}
        <div ref={bottomRef} />
      </div>
    </ScrollArea>
  );
}
