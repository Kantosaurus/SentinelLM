"use client";
import { useState, useEffect, useCallback } from "react";
import { fetchEvalSuites, fetchEvalVariants } from "@/lib/api";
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
  const [modelVariant, setModelVariant] = useState<"tuned" | "base">("tuned");
  const [variants, setVariants] = useState<string[]>([]);
  const [variantsLoaded, setVariantsLoaded] = useState(false);

  const { status, done, total, metrics, runId, activeVariant, start } =
    useEvalStream();

  useEffect(() => {
    fetchEvalSuites()
      .then(setSuites)
      .catch(() => setSuites([]));
  }, []);

  useEffect(() => {
    fetchEvalVariants()
      .then((data) => {
        setVariants(data.available);
        if (!data.available.includes("tuned")) {
          setModelVariant((prev) => (prev === "tuned" ? "base" : prev));
        }
      })
      .catch(() => {
        setVariants(["base"]);
        setModelVariant((prev) => (prev === "tuned" ? "base" : prev));
      })
      .finally(() => {
        setVariantsLoaded(true);
      });
  }, []);

  const tunedAvailable = variants.includes("tuned");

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
      modelVariant,
    });
  };

  const handleStartSuites = () => {
    if (selected.size === 0) return;
    start(Array.from(selected), sampleSize, seed, useFullDataset, true, {
      combinedSampleSize,
      shuffleCases,
      perturbPrompts,
      perturbProb,
      modelVariant,
    });
  };

  const variantLabel =
    activeVariant === "tuned"
      ? "Fine-tuned"
      : activeVariant === "base"
      ? "Base Qwen"
      : activeVariant;

  return (
    <ScrollArea className="h-full">
      <div className="mx-auto max-w-5xl px-6 py-8 md:px-12">
        <FadeIn>
          <div className="mb-2 flex items-center justify-between">
            <h1 className="font-heading text-xl font-bold tracking-tight">Evaluation</h1>
            <div className="flex items-center gap-3">
              {status === "running" && (
                <div className="flex items-center gap-2">
                  <div className="h-2 w-2 animate-pulse rounded-full bg-green-500" />
                  <span className="text-sm font-medium text-green-600 dark:text-green-400">
                    Running
                  </span>
                </div>
              )}
              {(status === "running" || status === "complete") &&
                variantLabel && (
                  <span className="text-sm text-muted-foreground">
                    Model: {variantLabel}
                  </span>
                )}
            </div>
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
                modelVariant={modelVariant}
                setModelVariant={setModelVariant}
                tunedAvailable={tunedAvailable}
                onStart={handleStart}
                onStartSuites={handleStartSuites}
                disableStart={!variantsLoaded}
                disableStartSuites={selected.size === 0 || !variantsLoaded}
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
