"use client";
import { useAnalyze } from "@/hooks/use-analyze";
import { ChatContainer } from "@/components/analyze/chat-container";
import { ChatInput } from "@/components/analyze/chat-input";
import { DemoScenarios } from "@/components/analyze/demo-scenarios";

export default function AnalyzePage() {
  const { messages, scenarios, loading, send } = useAnalyze();

  return (
    <div className="flex h-full flex-col">
      {messages.length === 0 ? (
        <DemoScenarios scenarios={scenarios} onSelect={send} />
      ) : (
        <ChatContainer messages={messages} loading={loading} />
      )}
      <ChatInput onSend={send} disabled={loading} />
    </div>
  );
}
