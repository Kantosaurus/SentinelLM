import type { AnalysisResult, DemoScenario } from "./types";

const API_BASE = "http://127.0.0.1:8000";

export async function fetchDemoScenarios(): Promise<DemoScenario[]> {
  const res = await fetch(`${API_BASE}/demo-scenarios`);
  if (!res.ok) throw new Error("Failed to fetch demo scenarios");
  const data = await res.json();
  return data.scenarios;
}

function getSessionId(): string {
  const KEY = "sentinellm.sessionId";
  if (typeof window === "undefined") return "server";
  let id = window.sessionStorage.getItem(KEY);
  if (!id) {
    id = crypto.randomUUID();
    window.sessionStorage.setItem(KEY, id);
  }
  return id;
}

export async function analyzePrompt(content: string): Promise<AnalysisResult> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content, session_id: getSessionId() }),
  });
  if (!res.ok) throw new Error("Analysis failed");
  return res.json();
}

export async function fetchEvalSuites(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/eval/suites`);
  if (!res.ok) throw new Error("Failed to fetch eval suites");
  const data = await res.json();
  return data.suites;
}

export function startEvalStream(
  suites: string[],
  sampleSize: number,
  seed: number,
  useFullDataset: boolean,
  signal?: AbortSignal,
  suitesOnly?: boolean,
  options?: {
    combinedSampleSize?: number | null;
    shuffleCases?: boolean;
    perturbPrompts?: boolean;
    perturbProb?: number;
    modelVariant?: "tuned" | "base";
  }
): Promise<Response> {
  return fetch(`${API_BASE}/eval/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      suites,
      sample_size: sampleSize,
      combined_sample_size: options?.combinedSampleSize ?? null,
      seed,
      shuffle_cases: options?.shuffleCases ?? true,
      perturb_prompts: options?.perturbPrompts ?? false,
      perturb_prob: options?.perturbProb ?? 0.15,
      use_full_dataset: useFullDataset,
      suites_only: suitesOnly ?? false,
      model_variant: options?.modelVariant ?? "tuned",
    }),
    signal,
  });
}

export async function fetchEvalVariants(): Promise<{ available: string[] }> {
  const res = await fetch(`${API_BASE}/eval/variants`);
  if (!res.ok) throw new Error("Failed to fetch eval variants");
  return res.json();
}

export function getEvalDownloadUrl(runId: string): string {
  return `${API_BASE}/eval/download/${runId}`;
}
