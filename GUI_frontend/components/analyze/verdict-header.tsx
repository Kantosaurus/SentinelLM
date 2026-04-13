import { motion } from "motion/react";
import { Badge } from "@/components/ui/badge";
import type { AnalysisResult } from "@/lib/types";
import { VERDICT_STYLES } from "@/lib/types";

export function VerdictHeader({ summary }: { summary: AnalysisResult["summary"] }) {
  const style = VERDICT_STYLES[summary.final_verdict];

  return (
    <div className="mb-4 flex flex-wrap items-center gap-2">
      <motion.span
        initial={{ scale: 0.8, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ type: "spring", stiffness: 400, damping: 20, delay: 0.1 }}
      >
        <Badge variant="outline" className={`${style.bg} ${style.text} border font-bold uppercase`}>
          {summary.final_verdict}
        </Badge>
      </motion.span>
      <span className="text-xs text-muted-foreground">•</span>
      <span className="text-xs text-muted-foreground">{summary.analysis_time_ms.toFixed(1)}ms</span>
      <span className="text-xs text-muted-foreground">•</span>
      <span className="text-xs text-muted-foreground">Risk: {summary.risk_score.toFixed(2)}</span>
      <span className="text-xs text-muted-foreground">•</span>
      {summary.dual_key_agreement ? (
        <Badge variant="outline" className="border-green-200 bg-green-50 text-xs text-green-600 dark:border-green-800 dark:bg-green-950 dark:text-green-400">
          Dual-key ✓
        </Badge>
      ) : (
        <Badge variant="outline" className="border-red-200 bg-red-50 text-xs text-red-600 dark:border-red-800 dark:bg-red-950 dark:text-red-400">
          Dual-key ✗
        </Badge>
      )}
    </div>
  );
}
