"use client";
import { useState, useEffect, useCallback } from "react";
import { fetchEvalSuites } from "@/lib/api";
import { useEvalStream } from "@/hooks/use-eval-stream";
import { SuiteSelector } from "@/components/eval/suite-selector";
import { EvalConfig } from "@/components/eval/eval-config";
import { EvalProgressBar } from "@/components/eval/progress-bar";
import { MetricsGrid } from "@/components/eval/metrics-grid";
import { DownloadButton } from "@/components/eval/download-button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { FadeIn } from "@/components/ui/fade-in";
import { StaggerContainer, StaggerItem } from "@/components/ui/stagger";

export default function EvalPage() {
  const [suites, setSuites] = useState<string[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [sampleSize, setSampleSize] = useState(100);
  const [combinedSampleSize, setCombinedSampleSize] = useState<number | null>(
    null
  );
  const [shuffleCases, setShuffleCases] = useState(true);
  const [perturbPrompts, setPerturbPrompts] = useState(false);
  const [perturbProb, setPerturbProb] = useState(0.15);
  const [seed, setSeed] = useState(42);
  const [useFullDataset, setUseFullDataset] = useState(false);

  const { status, done, total, metrics, runId, start } = useEvalStream();

  useEffect(() => {
    fetchEvalSuites()
      .then(setSuites)
      .catch(() => setSuites([]));
  }, []);

  const toggleSuite = useCallback((suite: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(suite)) next.delete(suite);
      else next.add(suite);
      return next;
    });
  }, []);

  const handleStart = () => {
    start(Array.from(selected), sampleSize, seed, useFullDataset, false, {
      combinedSampleSize,
      shuffleCases,
      perturbPrompts,
      perturbProb,
    });
  };

  const handleStartSuites = () => {
    if (selected.size === 0) return;
    start(Array.from(selected), sampleSize, seed, useFullDataset, true, {
      combinedSampleSize,
      shuffleCases,
      perturbPrompts,
      perturbProb,
    });
  };

  return (
    <ScrollArea className="h-full">
      <div className="mx-auto max-w-5xl px-6 py-8 md:px-12">
        <FadeIn>
          <div className="mb-2 flex items-center justify-between">
            <h1 className="font-heading text-xl font-bold tracking-tight">Evaluation</h1>
            {status === "running" && (
              <div className="flex items-center gap-2">
                <div className="h-2 w-2 animate-pulse rounded-full bg-green-500" />
                <span className="text-sm font-medium text-green-600 dark:text-green-400">
                  Running
                </span>
              </div>
            )}
          </div>
          <p className="mb-8 text-sm text-muted-foreground">
            Run benchmark suites against the analysis pipeline
          </p>
        </FadeIn>

        {status === "idle" && (
          <StaggerContainer className="grid gap-8 md:grid-cols-2">
            <StaggerItem>
              <SuiteSelector
                suites={suites}
                selected={selected}
                onToggle={toggleSuite}
              />
            </StaggerItem>
            <StaggerItem>
              <EvalConfig
                sampleSize={sampleSize}
                setSampleSize={setSampleSize}
                combinedSampleSize={combinedSampleSize}
                setCombinedSampleSize={setCombinedSampleSize}
                shuffleCases={shuffleCases}
                setShuffleCases={setShuffleCases}
                perturbPrompts={perturbPrompts}
                setPerturbPrompts={setPerturbPrompts}
                perturbProb={perturbProb}
                setPerturbProb={setPerturbProb}
                seed={seed}
                setSeed={setSeed}
                useFullDataset={useFullDataset}
                setUseFullDataset={setUseFullDataset}
                onStart={handleStart}
                onStartSuites={handleStartSuites}
                disableStart={false}
                disableStartSuites={selected.size === 0}
              />
            </StaggerItem>
          </StaggerContainer>
        )}

        {(status === "running" || status === "complete") && (
          <FadeIn delay={0.1}>
            <EvalProgressBar done={done} total={total} />
            <div className="mt-6">
              <MetricsGrid metrics={metrics} />
              <DownloadButton runId={runId} />
            </div>
          </FadeIn>
        )}
      </div>
    </ScrollArea>
  );
}
