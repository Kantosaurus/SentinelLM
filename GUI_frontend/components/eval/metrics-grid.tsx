import { Card, CardContent } from "@/components/ui/card";
import { AnimatedNumber } from "@/components/ui/animated-number";
import type { CategoryMetrics, EvalMetrics } from "@/lib/types";

// ---------------------------------------------------------------------------
// Scalar metric definitions
// ---------------------------------------------------------------------------

type ScalarKey = keyof Omit<EvalMetrics, "per_category">;

interface MetricDef {
  key: ScalarKey;
  label: string;
  format: (v: number) => string;
  color?: string;
}

type Section = {
  heading: string;
  cols: 2 | 3;
  metrics: MetricDef[];
};

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const ms = (v: number) => `${v.toFixed(1)} ms`;
const cnt = (v: number) => v.toFixed(0);

const SECTIONS: Section[] = [
  {
    heading: "Detection",
    cols: 2,
    metrics: [
      { key: "detection_rate",      label: "Detection Rate",      format: pct, color: "text-green-600 dark:text-green-400" },
      { key: "false_positive_rate", label: "False Positive Rate",  format: pct, color: "text-red-600 dark:text-red-400" },
      { key: "precision",           label: "Precision",            format: pct },
      { key: "recall",              label: "Recall",               format: pct },
    ],
  },
  {
    heading: "F1 & Classification",
    cols: 3,
    metrics: [
      { key: "f1_score",               label: "F1 Score",       format: pct },
      { key: "macro_f1",               label: "Macro F1",       format: pct },
      { key: "weighted_f1",            label: "Weighted F1",    format: pct },
      { key: "taxonomy_accuracy_top1", label: "Taxonomy Acc@1", format: pct },
      { key: "taxonomy_accuracy_top3", label: "Taxonomy Acc@3", format: pct },
    ],
  },
  {
    heading: "Latency",
    cols: 2,
    metrics: [
      { key: "latency_mean_ms", label: "Mean", format: ms, color: "text-blue-600 dark:text-blue-400" },
      { key: "latency_p50_ms",  label: "p50",  format: ms },
      { key: "latency_p95_ms",  label: "p95",  format: ms },
      { key: "latency_p99_ms",  label: "p99",  format: ms, color: "text-amber-600 dark:text-amber-400" },
    ],
  },
  {
    heading: "Summary",
    cols: 3,
    metrics: [
      { key: "total_cases",               label: "Total Cases",      format: cnt },
      { key: "correct_verdicts",          label: "Correct Verdicts", format: cnt, color: "text-green-600 dark:text-green-400" },
      { key: "invariant_compliance_rate", label: "Compliance Rate",  format: pct },
    ],
  },
];

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function MetricCard({ def, metrics }: { def: MetricDef; metrics: EvalMetrics | null }) {
  return (
    <Card>
      <CardContent className="p-4 text-center">
        <div className="mb-1 text-[10px] uppercase tracking-wider text-muted-foreground">
          {def.label}
        </div>
        <div className={`text-xl font-bold transition-all ${def.color ?? "text-foreground"}`}>
          {metrics ? (
            <AnimatedNumber
              value={metrics[def.key] as number}
              format={def.format}
              className=""
            />
          ) : (
            "—"
          )}
        </div>
      </CardContent>
    </Card>
  );
}

function SectionHeading({ label, first }: { label: string; first?: boolean }) {
  return (
    <p className={`mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground ${first ? "" : "mt-5"}`}>
      {label}
    </p>
  );
}

function PerCategoryTable({ data }: { data: Record<string, CategoryMetrics> | null }) {
  const entries = data
    ? Object.entries(data).sort(([a], [b]) => a.localeCompare(b))
    : [];

  return (
    <div className="mt-5">
      <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
        Per-Category Breakdown
      </p>
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b bg-muted/50 text-left text-[10px] uppercase tracking-wider text-muted-foreground">
              <th className="px-3 py-2">Category</th>
              <th className="px-3 py-2 text-right">TP</th>
              <th className="px-3 py-2 text-right">FP</th>
              <th className="px-3 py-2 text-right">FN</th>
              <th className="px-3 py-2 text-right">Precision</th>
              <th className="px-3 py-2 text-right">Recall</th>
              <th className="px-3 py-2 text-right">F1</th>
            </tr>
          </thead>
          <tbody>
            {entries.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-3 py-4 text-center text-muted-foreground">
                  {data === null ? "—" : "No category data"}
                </td>
              </tr>
            ) : (
              entries.map(([cat, m]) => (
                <tr key={cat} className="border-b last:border-0 hover:bg-muted/30">
                  <td className="px-3 py-2 font-mono font-medium">{cat}</td>
                  <td className="px-3 py-2 text-right">{Math.round(m.tp)}</td>
                  <td className="px-3 py-2 text-right">{Math.round(m.fp)}</td>
                  <td className="px-3 py-2 text-right">{Math.round(m.fn)}</td>
                  <td className="px-3 py-2 text-right">{pct(m.precision)}</td>
                  <td className="px-3 py-2 text-right">{pct(m.recall)}</td>
                  <td className="px-3 py-2 text-right font-medium">{pct(m.f1)}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main export
// ---------------------------------------------------------------------------

export function MetricsGrid({ metrics }: { metrics: EvalMetrics | null }) {
  return (
    <div>
      <h3 className="mb-3 text-sm font-semibold text-muted-foreground">
        Metrics <span className="font-normal text-muted-foreground/60">(live)</span>
      </h3>

      {SECTIONS.map((section, i) => (
        <div key={section.heading}>
          <SectionHeading label={section.heading} first={i === 0} />
          <div className={`grid gap-3 ${section.cols === 3 ? "grid-cols-3" : "grid-cols-2"}`}>
            {section.metrics.map((def) => (
              <MetricCard key={def.key} def={def} metrics={metrics} />
            ))}
          </div>
        </div>
      ))}

      <PerCategoryTable data={metrics ? metrics.per_category : null} />
    </div>
  );
}
