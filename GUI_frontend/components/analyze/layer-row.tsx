import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import type { LayerResult } from "@/lib/types";
import { VERDICT_STYLES } from "@/lib/types";

export function LayerRow({ layer }: { layer: LayerResult }) {
  const style = VERDICT_STYLES[layer.verdict];
  const isSkipped = layer.details?.toLowerCase().includes("skip") || layer.confidence === 0;

  return (
    <div className={`flex items-center gap-3 rounded-lg border bg-white px-3 py-2 dark:border-neutral-700 dark:bg-neutral-800 ${isSkipped ? "opacity-50" : ""}`}>
      <span className="w-20 text-sm font-semibold text-neutral-800 dark:text-neutral-200">{layer.layer_name}</span>
      <Badge variant="outline" className={`${style.bg} ${style.text} border text-[10px] uppercase`}>{layer.verdict}</Badge>
      <div className="flex-1">
        <Progress value={layer.confidence * 100} className="h-1" />
      </div>
      <span className="text-xs text-muted-foreground">{layer.confidence.toFixed(2)}</span>
      <span className="text-xs text-muted-foreground/60">{layer.analysis_time_ms.toFixed(1)}ms</span>
    </div>
  );
}
