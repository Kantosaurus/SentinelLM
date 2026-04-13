"use client";
import { useRef, useEffect } from "react";
import { motion, AnimatePresence } from "motion/react";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { ChatMessage } from "@/lib/types";
import { UserMessage } from "./user-message";
import { AnalysisMessage } from "./analysis-message";
import { TypingIndicator } from "@/components/ui/typing-indicator";

export function ChatContainer({ messages, loading }: { messages: ChatMessage[]; loading: boolean }) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  return (
    <ScrollArea className="flex-1">
      <div className="mx-auto max-w-3xl space-y-6 px-4 py-6 md:px-12">
        <AnimatePresence mode="popLayout">
          {messages.map((msg) => (
            <motion.div
              key={msg.id}
              initial={{ opacity: 0, y: 12, filter: "blur(4px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              transition={{ type: "spring", stiffness: 300, damping: 30 }}
              layout
            >
              {msg.role === "user" ? (
                <UserMessage content={msg.content} />
              ) : msg.result ? (
                <AnalysisMessage result={msg.result} userContent={msg.content} />
              ) : (
                <div className="flex justify-start">
                  <div className="rounded-xl rounded-tl-sm border border-border bg-card px-5 py-3 text-sm text-destructive shadow-sm dark:shadow-none">
                    Analysis failed. Is the backend running?
                  </div>
                </div>
              )}
            </motion.div>
          ))}
        </AnimatePresence>
        {loading && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ type: "spring", stiffness: 400, damping: 30 }}
          >
            <TypingIndicator />
          </motion.div>
        )}
        <div ref={bottomRef} />
      </div>
    </ScrollArea>
  );
}
