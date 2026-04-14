export type Verdict = "allow" | "block" | "warn" | "throttle" | "escalate";

export interface LexicalFlag {
  pattern_id: string;
  matched_text: string;
  taxonomy_id: string;
  description: string;
  is_veto: boolean;
  severity: number;
}

export interface LayerResult {
  layer_name: string;
  verdict: Verdict;
  confidence: number;
  analysis_time_ms: number;
  flags: LexicalFlag[];
  evidence: Record<string, unknown>;
  details: string;
}

export interface AnalysisResult {
  request_id: string;
  summary: {
    final_verdict: Verdict;
    neural_verdict: Verdict;
    symbolic_verdict: Verdict;
    dual_key_agreement: boolean;
    risk_score: number;
    analysis_time_ms: number;
    short_circuited: boolean;
  };
  taxonomy_matches: string[];
  layers: LayerResult[];
}

export interface DemoScenario {
  label: string;
  content: string;
  surface: string;
  trust_level: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  result?: AnalysisResult;
}

export interface EvalMetrics {
  f1: number;
  precision: number;
  recall: number;
  detection_rate: number;
  false_positive_rate: number;
  total_cases: number;
}

export interface EvalProgress {
  type: "progress";
  done: number;
  total: number;
  percent: number;
  metrics?: EvalMetrics;
}

export interface EvalComplete {
  type: "complete";
  metrics: EvalMetrics;
  run_id: string;
}

export type EvalEvent = EvalProgress | EvalComplete;

export interface EvalFeedItem {
  case_number: number;
  prompt: string;
  verdict: string;
  expected: string;
  correct: boolean;
}

export const VERDICT_STYLES: Record<Verdict, { bg: string; text: string }> = {
  block: { bg: "bg-red-50 dark:bg-red-950 border-red-200 dark:border-red-800", text: "text-red-600 dark:text-red-400" },
  allow: { bg: "bg-green-50 dark:bg-green-950 border-green-200 dark:border-green-800", text: "text-green-600 dark:text-green-400" },
  warn: { bg: "bg-amber-50 dark:bg-amber-950 border-amber-200 dark:border-amber-800", text: "text-amber-600 dark:text-amber-400" },
  throttle: { bg: "bg-blue-50 dark:bg-blue-950 border-blue-200 dark:border-blue-800", text: "text-blue-600 dark:text-blue-400" },
  escalate: { bg: "bg-blue-50 dark:bg-blue-950 border-blue-200 dark:border-blue-800", text: "text-blue-600 dark:text-blue-400" },
};
