"use client";
import { useState, useCallback, useRef } from "react";
import type { EvalMetrics, EvalEvent } from "@/lib/types";
import { startEvalStream } from "@/lib/api";

type EvalStatus = "idle" | "running" | "complete";

export function useEvalStream() {
  const [status, setStatus] = useState<EvalStatus>("idle");
  const [done, setDone] = useState(0);
  const [total, setTotal] = useState(0);
  const [metrics, setMetrics] = useState<EvalMetrics | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [activeVariant, setActiveVariant] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const start = useCallback(
    async (
      suites: string[],
      sampleSize: number,
      seed: number,
      useFullDataset: boolean,
      suitesOnly = false,
      options?: {
        combinedSampleSize?: number | null;
        shuffleCases?: boolean;
        perturbPrompts?: boolean;
        perturbProb?: number;
        modelVariant?: "tuned" | "base";
      }
    ) => {
      setStatus("running");
      setDone(0);
      setTotal(0);
      setMetrics(null);
      setRunId(null);
      setActiveVariant(null);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const res = await startEvalStream(
          suites,
          sampleSize,
          seed,
          useFullDataset,
          controller.signal,
          suitesOnly,
          options
        );
        if (!res.ok || !res.body) throw new Error("SSE stream failed");

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done: streamDone, value } = await reader.read();
          if (streamDone) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";

          for (const line of lines) {
            if (!line.startsWith("data: ")) continue;
            const json = line.slice(6).trim();
            if (!json) continue;

            try {
              const event: EvalEvent = JSON.parse(json);
              if (event.type === "progress") {
                setDone(event.done);
                setTotal(event.total);
                if (event.metrics) setMetrics(event.metrics);
                if (event.model_variant) setActiveVariant(event.model_variant);
              } else if (event.type === "complete") {
                setMetrics(event.metrics);
                setRunId(event.run_id);
                if (event.model_variant) setActiveVariant(event.model_variant);
                setStatus("complete");
              }
            } catch {
              // skip malformed events
            }
          }
        }
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setStatus("idle");
        }
      }
    },
    []
  );

  const abort = useCallback(() => {
    abortRef.current?.abort();
    setStatus("idle");
    setActiveVariant(null);
  }, []);

  return { status, done, total, metrics, runId, activeVariant, start, abort };
}
