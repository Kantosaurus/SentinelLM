"use client";
import { useState, useEffect, useCallback } from "react";
import type { ChatMessage, DemoScenario } from "@/lib/types";
import { fetchDemoScenarios, analyzePrompt } from "@/lib/api";

export function useAnalyze() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [scenarios, setScenarios] = useState<DemoScenario[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetchDemoScenarios()
      .then(setScenarios)
      .catch(() => setScenarios([]));
  }, []);

  const send = useCallback(async (content: string) => {
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content,
    };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const result = await analyzePrompt(content);
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content,
        result,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch {
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content,
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  }, []);

  return { messages, scenarios, loading, send };
}
