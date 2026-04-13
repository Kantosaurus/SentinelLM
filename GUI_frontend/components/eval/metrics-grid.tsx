import { Card, CardContent } from "@/components/ui/card";
import { AnimatedNumber } from "@/components/ui/animated-number";
import type { EvalMetrics } from "@/lib/types";

interface MetricDef {
  key: keyof EvalMetrics;
  label: string;
  format: (v: number) => string;
  color?: string;
}

const METRICS: MetricDef[] = [
  { key: "detection_rate", label: "Detection Rate", format: (v) => `${(v * 100).toFixed(1)}%`, color: "text-green-600 dark:text-green-400" },
  { key: "false_positive_rate", label: "False Positive", format: (v) => `${(v * 100).toFixed(1)}%`, color: "text-red-600 dark:text-red-400" },
  { key: "precision", label: "Precision", format: (v) => v.toFixed(3) },
  { key: "recall", label: "Recall", format: (v) => v.toFixed(3) },
  { key: "f1", label: "F1 Score", format: (v) => v.toFixed(3) },
  { key: "total_cases", label: "Total Cases", format: (v) => v.toString() },
];

export function MetricsGrid({ metrics }: { metrics: EvalMetrics | null }) {
  return (
    <div>
      <h3 className="mb-3 text-sm font-semibold text-muted-foreground">
        Metrics <span className="font-normal text-muted-foreground/60">(live)</span>
      </h3>
      <div className="grid grid-cols-2 gap-3">
        {METRICS.map((m) => (
          <Card key={m.key}>
            <CardContent className="p-4 text-center">
              <div className="mb-1 text-[10px] uppercase tracking-wider text-muted-foreground">
                {m.label}
              </div>
              <div className={`text-xl font-bold transition-all ${m.color ?? "text-foreground"}`}>
                {metrics ? (
                  <AnimatedNumber value={metrics[m.key]} format={m.format} className="" />
                ) : (
                  "—"
                )}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
